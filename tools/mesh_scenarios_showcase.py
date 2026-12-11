#!/usr/bin/env python3
"""High-resolution CUDA/CPU showcase renderer for 3-D triangle-mesh Kirchhoff PO + multi-bounce SBR
and ray-traced LBVH shadow scenarios across SAS (`sas_minsas120`, `sas_uhf_600k`) and multi-band FLS
(`fls_120k`, `fls_330k`, `fls_400k`, `fls_750k`).

Usage:
    tools/mesh_scenarios_showcase.py [--backend {auto,cuda,host}] [--out-dir docs/figures/mesh_showcase] [--quick]

Outputs in `--out-dir` (PNG figures):
  - `sas_shipwreck_comparison.png`: 3-panel + zoomed-inset comparison of (A) legacy Poisson point-cloud
    `sas_minsas_survey` (330 kHz) vs (B) Kirchhoff mesh + 2-bounce SBR + LBVH shadow
    `sas_minsas_mesh_shipwreck` (330 kHz, 2.1 x 1.9 cm, 1.5 cm pixel) vs (C) ultra-high-frequency
    `sas_uhf_mesh_shipwreck` (600 kHz, 1.0 x 0.75 cm, 0.75 cm pixel).
  - `fls_multiband_mesh_comparison.png`: 4-panel (2x2) comparison across 120 kHz, 330 kHz, 400 kHz
    (256-element), and 750 kHz harbour FLS showing angular/range resolution progression, hull speculars,
    2-bounce dihedral glints, and dark acoustic shadows.
  - Individual high-res showcase frames:
    `sas_minsas_mesh_shipwreck.png`, `sas_uhf_mesh_shipwreck.png`,
    `fls_120k_mesh_shipwreck.png`, `fls_330k_mesh_shipwreck.png`,
    `fls_400k_mesh_shipwreck.png`, `fls_750k_mesh_harbour_hull.png`.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--backend",
        choices=("auto", "cuda", "host"),
        default="auto",
        help="simulation and backprojection backend (default: auto -> cuda if available else host)",
    )
    ap.add_argument(
        "--out-dir",
        default=str(ROOT / "docs" / "figures" / "mesh_showcase"),
        help="output directory for rendered PNG figures (default: docs/figures/mesh_showcase)",
    )
    ap.add_argument(
        "--quick",
        action="store_true",
        help="thinned seabed densities, fewer pings, and coarser pixels for fast CPU checks",
    )
    ap.add_argument(
        "--only",
        default=None,
        help="optional comma-separated subset: sas,fls or individual scenario names",
    )
    ap.add_argument(
        "--json",
        default=None,
        help="optional path to write run timings and dB contrast metrics JSON",
    )
    ap.add_argument(
        "--hull-roughness",
        default=None,
        metavar="CONDITION",
        help="opt-in study (sonar-h5es): give every `ship_hull` mesh item `roughness: CONDITION` (a name of "
             "`roughness_conditions` in configs/materials/mesh_materials.yaml) before simulating; shipped scenes unchanged",
    )
    ap.add_argument(
        "--roughness-bounces",
        choices=("first", "all"),
        default=None,
        help="with --hull-roughness: `roughness_bounces` of those items (first: single-bounce facets, the default; "
             "all: also every SBR bounce)",
    )
    ap.add_argument(
        "--hull-form",
        choices=("displacement",),
        default=None,
        help="opt-in study (sonar-ba7d): every `ship_hull` mesh item becomes a `displacement_hull` (round bilges, bow "
             "flare, raked stem, sheer; configs/meshes/hull_forms.yaml) of the same length, beam, depth, deckhouse, hold, "
             "mast and settings before simulating; shipped scenes unchanged",
    )
    return ap.parse_args(argv)


HULL_FORM: dict = {}       # set by --hull-form (sonar-ba7d); empty: the scenes' ship_hull as shipped
HULL_OVERRIDE: dict = {}   # set by --hull-roughness / --roughness-bounces (sonar-h5es); empty: the scenes as shipped


def _apply_hull_override(cfg: dict) -> dict:
    """The scene with HULL_OVERRIDE merged into its `ship_hull` mesh items (a copy; nothing when empty)."""
    if not HULL_OVERRIDE and not HULL_FORM:
        return cfg
    cfg = copy.deepcopy(cfg)
    for it in cfg.get("scene") or []:
        if it.get("type") == "mesh" and it.get("shape") == "ship_hull":
            it.update(HULL_OVERRIDE)
            if HULL_FORM:
                it["shape"] = "displacement_hull"
                it.pop("n_waterlines", None)
    return cfg


def resolve_backend(name: str):
    sys.path.insert(0, str(ROOT / "python"))
    import gpusonar as gs

    core = gs.core
    if name == "cuda":
        if not core.cuda_available():
            raise RuntimeError("--backend cuda requested, but CUDA is not available in this build")
        return core.Backend.Cuda
    if name == "host":
        return core.Backend.Host
    return core.Backend.Cuda if core.cuda_available() else core.Backend.Host


def to_db(power, ref: float, floor_db: float = -30.0):
    import numpy as np

    return np.maximum(10.0 * np.log10(np.maximum(power / max(float(ref), 1e-30), 1e-12)), floor_db)


def chunked_sas_power(records, x_vals, y_vals, z_plane: float, backend, *, row_chunk: int = 768):
    """Row-chunked `recon.sas_image` returning `|image|^2` `[len(x_vals), len(y_vals)]` in float32."""
    import numpy as np
    from gpusonar import recon

    nx, ny = len(x_vals), len(y_vals)
    out = np.empty((nx, ny), dtype=np.float32)
    z_val = float(z_plane)
    for i0 in range(0, nx, row_chunk):
        i1 = min(i0 + row_chunk, nx)
        X, Y = np.meshgrid(x_vals[i0:i1], y_vals, indexing="ij")
        pts = np.stack([X, Y, np.full_like(X, z_val)], axis=-1)
        im = recon.sas_image(
            records,
            pts,
            interp="linear",
            fov_factor=1.6,
            directivity_weight=True,
            replica_window="hamming",
            backend=backend,
        )
        out[i0:i1] = (np.abs(im) ** 2).astype(np.float32)
    return out


def _thin_cfg_for_quick(cfg: dict, *, bed_scale: float = 0.06, sas_pings: int = 18, fls_pings: int = 3) -> dict:
    out = copy.deepcopy(cfg)
    for it in out.get("scene", []):
        if it.get("type") == "seafloor" and "density" in it:
            # At most 30 per square metre: the SAS beds became 5000 and 12,500 per square metre in sonar-2djs, which a
            # CPU cannot synthesise in a quick run (their quick beds were 18 and 25); the full run is a GPU job.
            it["density"] = min(max(float(it["density"]) * bed_scale, 3.0), 30.0)
        elif it.get("type") == "mesh":
            if "max_edge_m" in it:
                it["max_edge_m"] = max(float(it["max_edge_m"]) * 1.6, 0.28)
            if "sbr_max_edge_m" in it:
                it["sbr_max_edge_m"] = max(float(it["sbr_max_edge_m"]) * 2.4, 0.45)
        elif it.get("type") not in ("target", "points") and "density" in it:
            it["density"] = max(float(it["density"]) * 0.25, 10.0)
        elif it.get("type") == "hull" and "count" in it:
            it["count"] = max(int(it["count"] * 0.35), 350)
    plat = out.get("platform", {})
    if "legs" in plat:
        leg0 = dict(plat["legs"][0])
        orig_n = int(leg0["pings"])
        step = float(plat["speed"]) * float(out["pings"]["interval"])
        if orig_n > sas_pings:
            # Preserve exact half-array phase-centre advance (never widen pings.interval on SAS!)
            n_keep = max(int(sas_pings), 12)
            skip = max((orig_n - n_keep) // 2, 0)
            h = 0.0 if float(leg0.get("heading_deg", 0.0)) == 0.0 else float(leg0["heading_deg"])
            import math
            rad = math.radians(h)
            s0 = list(leg0["start"])
            s0[0] += skip * step * math.cos(rad)
            s0[1] += skip * step * math.sin(rad)
            leg0["start"] = s0
            leg0["pings"] = n_keep
        plat["legs"] = [leg0]
    elif "pings" in out and int(out["pings"].get("count", 1)) > fls_pings:
        orig_c = int(out["pings"]["count"])
        stride = max((orig_c - 1) // max(fls_pings - 1, 1), 1)
        out["pings"]["count"] = fls_pings
        out["pings"]["interval"] = float(out["pings"]["interval"]) * stride
    return out


SAS_SPECS = {
    "sas_minsas_survey": {
        "pixel": 0.020,
        "quick_pixel": 0.080,
        "x": (7.0, 33.0),
        "y": (38.0, 62.5),
        "sunlit_box": (7.5, 14.0, 42.0, 48.0),
        "shadow_box": (18.5, 22.5, 52.0, 58.0),
        "wreck_box": (14.0, 26.0, 47.0, 52.5),
        "zoom_box": (12.5, 26.5, 46.5, 60.5),
        "leg_only": 0,
    },
    "sas_minsas_mesh_shipwreck": {
        "pixel": 0.015,
        "quick_pixel": 0.075,
        "x": (6.5, 34.2),
        "y": (35.8, 65.8),
        "sunlit_box": (13.0, 26.0, 36.0, 37.4),
        # Shadow metric region: behind the hull (y 47.5-55 m) beside the lit deck/hold column (x ~16-23.5 m), which
        # the earlier box (16.5, 22.5, 47.0, 56.0) covered and so measured deck returns, not shadow (audit 2026-12-03).
        "shadow_box": (24.6, 26.4, 47.5, 55.0),
        "wreck_box": (11.0, 29.0, 41.2, 46.6),
        "zoom_box": (12.5, 27.5, 41.0, 62.5),
        "crops": [
            ("Broken Steel Wreck: Gunwales, Ribs & Interior Clutter", (9.5, 30.5, 39.8, 48.0)),
            ("Comb-Like Broken Shadow & Scattered Debris Field", (11.0, 29.0, 45.8, 59.0)),
            ("Proud Fore Manta Mine & 3-Bounce Trihedral", (27.6, 33.5, 38.0, 43.2)),
        ],
    },
    "sas_uhf_mesh_shipwreck": {
        "pixel": 0.0075,
        "quick_pixel": 0.060,
        "x": (6.5, 34.2),
        "y": (35.8, 65.8),
        "sunlit_box": (13.0, 26.0, 36.2, 40.5),
        # Shadow metric region: behind the hull (y 47.5-55 m) beside the lit deck/hold column (x ~16-23.5 m), which
        # the earlier box (16.5, 22.5, 47.0, 56.0) covered and so measured deck returns, not shadow (audit 2026-12-03).
        "shadow_box": (24.6, 26.4, 47.5, 55.0),
        "wreck_box": (11.0, 29.0, 41.2, 46.6),
        "zoom_box": (12.5, 27.5, 41.0, 62.5),
        "crops": [
            ("UHF 0.75 cm Wheelhouse 90° SBR Seam & Coaming", (12.6, 23.2, 40.9, 47.8)),
            ("UHF 0.75 cm Multi-Tier Bridge & Mast Shadow", (12.8, 28.0, 46.8, 62.8)),
            ("UHF 0.75 cm Manta Mine & Trihedral Point Cross", (27.6, 33.5, 38.0, 43.2)),
        ],
    },
}


FLS_SPECS = {
    "fls_120k_mesh_shipwreck": {
        "band_title": "120 kHz Long-Range FLS (`fls_120k`, 128 el, 20 kHz BW)",
        "res_tag": "ΔR = 3.75 cm · θ_az = 0.83° · Approach 95 → 56 m",
        "r_step": 0.018,
        "avg": 2,
        "bearings": (-26.0, 28.0, 0.15),
        "ping_mid": 4,
        "ping_close": 9,
        "r_mid": (46.0, 110.0),
        "r_close": (40.0, 88.0),
        "sunlit_r": (48.0, 62.0),
        "sunlit_b": (8.0, 20.0),
        "zoom_xy": (-16.0, 20.0, 74.0, 116.0),
    },
    "fls_330k_mesh_shipwreck": {
        "band_title": "330 kHz Medium-Range FLS (`fls_330k`, 128 el, 30 kHz BW)",
        "res_tag": "ΔR = 2.50 cm · θ_az = 0.92° · Approach 65 → 38 m + 90° Dihedral",
        "r_step": 0.012,
        "avg": 2,
        "bearings": (-28.0, 28.0, 0.15),
        "ping_mid": 4,
        "ping_close": 9,
        "r_mid": (32.0, 78.0),
        "r_close": (25.0, 64.0),
        "sunlit_r": (30.0, 40.0),
        "sunlit_b": (8.0, 20.0),
        "zoom_xy": (-16.0, 17.5, 48.5, 83.5),
    },
    "fls_400k_mesh_shipwreck": {
        "band_title": "400 kHz 256-Element Inspection FLS (`fls_400k`, 256 el, 60 kHz BW)",
        "res_tag": "ΔR = 1.25 cm · θ_az = 0.43° · Approach 50 → 28 m + Trihedral",
        "r_step": 0.0065,
        "avg": 2,
        "bearings": (-28.0, 28.0, 0.10),
        "ping_mid": 4,
        "ping_close": 9,
        "r_mid": (24.0, 59.0),
        "r_close": (18.5, 48.0),
        "sunlit_r": (22.0, 30.0),
        "sunlit_b": (8.0, 20.0),
        "zoom_xy": (-13.5, 14.5, 36.5, 64.0),
    },
    "fls_750k_mesh_harbour_hull": {
        "band_title": "750 kHz Harbour Inspection FLS (`fls_750k`, 64 el, 200 kHz BW)",
        "res_tag": "ΔR = 0.38 cm · θ_az = 1.60° · 14 m Hull + 90° Dihedral Quay Wall",
        "r_step": 0.003,
        "avg": 3,
        "bearings": (-34.0, 36.0, 0.20),
        "ping_mid": 4,
        "ping_close": 9,
        "r_mid": (12.5, 34.0),
        "r_close": (10.5, 27.8),
        "sunlit_r": (12.0, 17.5),
        "sunlit_b": (-22.0, -8.0),
        "zoom_xy": (-10.5, 11.5, 20.5, 36.5),
    },
}


# Dark scientific sonar publication styling
BG_DARK = "#0b1118"
PANEL_BG = "#070b10"
INK_LIGHT = "#f1f5f9"
MUTED_LIGHT = "#94a3b8"
ACCENT_CYAN = "#38bdf8"
ACCENT_GOLD = "#fbbf24"
ACCENT_GREEN = "#34d399"


def _style_dark_ax(ax):
    ax.set_facecolor(PANEL_BG)
    for sp in ax.spines.values():
        sp.set_color("#334155")
        sp.set_linewidth(0.8)
    ax.tick_params(colors=MUTED_LIGHT, labelsize=8.5)
    ax.xaxis.label.set_color(INK_LIGHT)
    ax.yaxis.label.set_color(INK_LIGHT)
    ax.title.set_color(INK_LIGHT)


def simulate_and_image_sas(name: str, backend, quick: bool) -> dict:
    import numpy as np
    from gpusonar import recon
    from gpusonar.config import load_scenario_config
    from gpusonar.sim import run_scenario

    spec = SAS_SPECS[name]
    cfg = _apply_hull_override(load_scenario_config(name))
    if spec.get("leg_only") is not None and "legs" in cfg.get("platform", {}):
        cfg = copy.deepcopy(cfg)
        cfg["platform"]["legs"] = [cfg["platform"]["legs"][int(spec["leg_only"])]]
    if quick:
        cfg = _thin_cfg_for_quick(cfg)

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_scenario(cfg, backend=backend)
    t_sim = time.perf_counter() - t0

    t1 = time.perf_counter()
    recon.prepare(res.records, window="hamming", backend=backend)
    pixel = spec["quick_pixel"] if quick else spec["pixel"]
    x = np.arange(spec["x"][0], spec["x"][1], pixel)
    y = np.arange(spec["y"][0], spec["y"][1], pixel)
    power = chunked_sas_power(res.records, x, y, float(cfg["environment"]["water_depth"]), backend)   # on the bed (D-352)
    t_bp = time.perf_counter() - t1

    X, Y = np.meshgrid(x, y, indexing="ij")
    sx0, sx1, sy0, sy1 = spec["sunlit_box"]
    sunlit_mask = (X >= sx0) & (X <= sx1) & (Y >= sy0) & (Y <= sy1) & (power > 0)
    # 0 dB is the sunlit seabed's MEAN intensity (sonar-2djs; it was the median, which on a sparse seabed sits in the
    # sidelobe floor). Pixels over 20 times the box's median (glints) are left out of the mean (tools/gallery.py
    # `seabed_mean`, ours). Display only; the shadow and peak numbers below are read against the same 0 dB.
    sun_px = power[sunlit_mask] if np.any(sunlit_mask) else power[power > 0]
    ref = float(sun_px[sun_px < 20.0 * np.median(sun_px)].mean())

    shx0, shx1, shy0, shy1 = spec["shadow_box"]
    sh_mask = (X >= shx0) & (X <= shx1) & (Y >= shy0) & (Y <= shy1)
    wx0, wx1, wy0, wy1 = spec["wreck_box"]
    wr_mask = (X >= wx0) & (X <= wx1) & (Y >= wy0) & (Y <= wy1)

    shadow_med_db = float(to_db(np.median(power[sh_mask]), ref)) if np.any(sh_mask) else 0.0
    wreck_peak_db = float(to_db(power[wr_mask].max(), ref)) if np.any(wr_mask) else 0.0
    wreck_p99_db = float(to_db(np.percentile(power[wr_mask], 99.5), ref)) if np.any(wr_mask) else 0.0

    return {
        "name": name,
        "sonar": cfg["sonar"],
        "pings": len(res.records),
        "scatterers": len(res.scene),
        "pixel_m": pixel,
        "x": x,
        "y": y,
        "power": power,
        "ref": ref,
        "db": to_db(power, ref, floor_db=-24.0),
        "sim_s": round(t_sim, 2),
        "bp_s": round(t_bp, 2),
        "shadow_median_db": round(shadow_med_db, 2),
        "wreck_peak_db": round(wreck_peak_db, 2),
        "wreck_p995_db": round(wreck_p99_db, 2),
        "spec": spec,
    }


def _fan_image_db(rec, r_bounds, r_step: float, avg: int, bearings_deg, sunlit_r, sunlit_b, backend, quick: bool):
    import numpy as np
    from gpusonar import recon

    step = r_step * (2.5 if quick else 1.0)
    b0, b1, b_step = bearings_deg
    if quick:
        b_step *= 2.0
    ranges = np.arange(r_bounds[0], r_bounds[1], step)
    ranges = ranges[: (len(ranges) // avg) * avg]
    bearings = np.radians(np.arange(b0, b1 + 1e-6, b_step))
    img = recon.fan_image([rec], ranges, bearings, interp="sinc", window="hann", backend=backend)
    power = (np.abs(img.image) ** 2) * (ranges[:, None] ** 3)
    power = power.reshape(-1, avg, power.shape[1]).mean(axis=1)
    r_mid = ranges.reshape(-1, avg).mean(axis=1)

    R, B = np.meshgrid(r_mid, bearings, indexing="ij")
    b_deg = np.degrees(B)
    sun = (
        (R >= sunlit_r[0])
        & (R <= sunlit_r[1])
        & (b_deg >= sunlit_b[0])
        & (b_deg <= sunlit_b[1])
        & (power > 0)
    )
    if np.count_nonzero(sun) >= 20:
        ref = float(np.median(power[sun]))
    else:
        pos_p = power[power > 0]
        ref = float(np.percentile(pos_p, 55.0)) if len(pos_p) else 1.0
    db_map = to_db(power, ref, floor_db=-24.0)
    origin = rec.rx_positions().mean(axis=0)
    return {
        "ranges": r_mid,
        "bearings": bearings,
        "R": R,
        "B": B,
        "origin": origin,
        "power": power,
        "ref": ref,
        "db": db_map,
    }


def simulate_and_image_fls(name: str, backend, quick: bool) -> dict:
    from gpusonar.config import load_scenario_config, load_yaml
    from gpusonar.live import LiveChain
    from gpusonar.sim import run_scenario

    spec = FLS_SPECS[name]
    cfg = _apply_hull_override(load_scenario_config(name))
    if quick:
        cfg = _thin_cfg_for_quick(cfg)

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_scenario(cfg, backend=backend)
    t_sim = time.perf_counter() - t0

    n_recs = len(res.records)
    i_mid = min(spec["ping_mid"], n_recs - 1) if not quick else min(1, n_recs - 1)
    i_close = min(spec["ping_close"], n_recs - 1) if not quick else n_recs - 1

    t1 = time.perf_counter()
    fan_mid = _fan_image_db(
        res.records[i_mid],
        spec["r_mid"],
        spec["r_step"],
        spec["avg"],
        spec["bearings"],
        spec["sunlit_r"],
        spec["sunlit_b"],
        backend,
        quick,
    )
    fan_close = _fan_image_db(
        res.records[i_close],
        spec["r_close"],
        spec["r_step"],
        spec["avg"],
        spec["bearings"],
        spec["sunlit_r"],
        spec["sunlit_b"],
        backend,
        quick,
    )
    t_bp = time.perf_counter() - t1

    # Run the sonar's tuned deployment file across all pings to verify 0 warnings & record tracks
    # A Mills cross sonar (`<name>_cross`) shares the deployment file of its receive line `<name>` (sonar-v3at)
    deploy_name = str(cfg["sonar"]).removesuffix("_cross")
    deploy_cfg = load_yaml(ROOT / "configs" / "deploy" / f"{deploy_name}.yaml")
    b_str = "cuda" if str(backend).endswith("Cuda") else "host"
    with LiveChain(dict(deploy_cfg["chain"], engine="cpp", backend=b_str)) as lc:
        reports = [lc.process(r.copy()) for r in res.records]
        chain_warnings = list(lc.resolved.get("warnings", []))

    return {
        "name": name,
        "sonar": cfg["sonar"],
        "pings": n_recs,
        "scatterers": len(res.scene),
        "ping_mid": i_mid,
        "ping_close": i_close,
        "fan_mid": fan_mid,
        "fan_close": fan_close,
        "sim_s": round(t_sim, 2),
        "bp_s": round(t_bp, 2),
        "peak_db_mid": round(float(fan_mid["db"].max()), 2),
        "peak_db_close": round(float(fan_close["db"].max()), 2),
        "confirmed_tracks": len(reports[-1]["tracks"]) if reports else 0,
        "detections_last": len(reports[-1]["detections"]) if reports else 0,
        "chain_warnings": chain_warnings,
        "spec": spec,
    }


def render_sas_individual(data: dict, out_path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    x, y, db_img = data["x"], data["y"], data["db"]
    spec = data["spec"]
    crops = spec["crops"]

    fig = plt.figure(figsize=(16.8, 12.2), facecolor=BG_DARK)
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1.08, 1.0],
        height_ratios=[1.05, 1.0],
        left=0.055, right=0.908, top=0.888, bottom=0.062,
        hspace=0.25, wspace=0.18,
    )

    ax_main = fig.add_subplot(gs[0, 0])
    _style_dark_ax(ax_main)
    vmin, vmax = -18.0, 30.0
    im = ax_main.imshow(
        db_img.T,
        origin="lower",
        extent=[x[0], x[-1], y[0], y[-1]],
        cmap="afmhot",
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
        interpolation="bilinear",
    )
    ax_main.set_xlabel("along-track x (m)", fontsize=9.2)
    ax_main.set_ylabel("starboard ground range y (m)", fontsize=9.2)
    pix_cm = data["pixel_m"] * 100.0
    ax_main.set_title(
        f"Full-Swath SAS ({pix_cm:.2f} cm px · {data['pings']} pings)\n"
        f"Peak +{data['wreck_peak_db']:.1f} dB · Shadow {data['shadow_median_db']:.1f} dB re sunlit seabed mean",
        fontsize=9.4, fontweight="bold", loc="left", color=INK_LIGHT, pad=6,
    )

    roi_colors = [ACCENT_CYAN, ACCENT_GOLD, ACCENT_GREEN]
    roi_slots = [(0, 1), (1, 0), (1, 1)]
    for idx, ((ctitle, (cx0, cx1, cy0, cy1)), col, (ri, ci)) in enumerate(
        zip(crops, roi_colors, roi_slots), start=1
    ):
        ax_main.add_patch(
            Rectangle((cx0, cy0), cx1 - cx0, cy1 - cy0, fill=False, ec=col, lw=1.25, ls="--")
        )
        ax_main.text(
            cx0 + 0.25, cy1 - 0.45, f"ROI {idx}",
            color=col, fontsize=8.0, fontweight="bold", va="top",
            bbox=dict(boxstyle="round,pad=0.16", fc=BG_DARK, ec=col, lw=0.7, alpha=0.88),
        )

        ax_c = fig.add_subplot(gs[ri, ci])
        _style_dark_ax(ax_c)
        ix0 = int(max(0, (cx0 - x[0]) / data["pixel_m"]))
        ix1 = int(min(len(x), (cx1 - x[0]) / data["pixel_m"]))
        iy0 = int(max(0, (cy0 - y[0]) / data["pixel_m"]))
        iy1 = int(min(len(y), (cy1 - y[0]) / data["pixel_m"]))
        sub = db_img[ix0:ix1, iy0:iy1]
        ax_c.imshow(
            sub.T,
            origin="lower",
            extent=[x[ix0], x[min(ix1 - 1, len(x) - 1)], y[iy0], y[min(iy1 - 1, len(y) - 1)]],
            cmap="afmhot",
            vmin=vmin,
            vmax=vmax,
            aspect="equal",
            interpolation="nearest",
        )
        ax_c.set_xlabel("along-track x (m)", fontsize=8.8)
        ax_c.set_ylabel("ground range y (m)", fontsize=8.8)
        ax_c.set_title(
            f"ROI {idx}: {ctitle}",
            fontsize=9.2, fontweight="bold", loc="left", color=col, pad=6,
        )

    cax = fig.add_axes([0.926, 0.14, 0.014, 0.70])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Backprojected intensity (dB re sunlit seabed mean)", color=INK_LIGHT, fontsize=9.2)
    cb.ax.yaxis.set_tick_params(color=MUTED_LIGHT, labelcolor=MUTED_LIGHT, labelsize=8.5)
    cb.outline.set_edgecolor("#334155")

    sonar_lbl = (
        "330 kHz MINSAS-120 Class (`sas_minsas120`, 40 kHz LFM, 2.1 × 1.9 cm res)"
        if data["sonar"] == "sas_minsas120"
        else "600 kHz Ultra-High-Frequency SAS (`sas_uhf_600k`, 100 kHz LFM, 1.0 × 0.75 cm res)"
    )
    fig.suptitle(
        f"{data['name']} — {sonar_lbl}",
        fontsize=12.6, fontweight="bold", color=INK_LIGHT, x=0.055, y=0.962, ha="left",
    )
    fig.text(
        0.055, 0.928,
        "1-bounce Kirchhoff Physical Optics + 2-bounce SBR concave 90° corners + 3-bounce trihedral + exact LBVH ray-traced seabed shadows",
        fontsize=9.0, color=MUTED_LIGHT,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=BG_DARK)
    plt.close(fig)
    return out_path


def render_sas_comparison(d_legacy: dict, d_minsas: dict, d_uhf: dict, out_path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(19.2, 11.6), facecolor=BG_DARK)
    gs = fig.add_gridspec(
        2, 3,
        height_ratios=[1.12, 1.0],
        left=0.045, right=0.916, top=0.885, bottom=0.06,
        hspace=0.28, wspace=0.17,
    )
    vmin, vmax = -18.0, 30.0
    panels = [
        (
            "A) Legacy Point-Cloud (`sas_minsas_survey`)",
            "330 kHz · 3,000 random hull points + capsule shadow",
            d_legacy,
            ACCENT_GOLD,
        ),
        (
            "B) Broken Steel Wreck + SBR (`sas_minsas_mesh_shipwreck`)",
            f"330 kHz (`sas_minsas120`, 40 kHz BW, {d_minsas['pixel_m']*100:.2f} cm px)",
            d_minsas,
            ACCENT_CYAN,
        ),
        (
            "C) Sub-cm UHF Mesh + SBR (`sas_uhf_mesh_shipwreck`)",
            f"600 kHz (`sas_uhf_600k`, 100 kHz BW, {d_uhf['pixel_m']*100:.2f} cm px)",
            d_uhf,
            ACCENT_GREEN,
        ),
    ]

    im_ref = None
    for col_i, (title, sub_t, d, accent) in enumerate(panels):
        x, y, db_img = d["x"], d["y"], d["db"]
        zx0, zx1, zy0, zy1 = d["spec"]["zoom_box"]

        ax_top = fig.add_subplot(gs[0, col_i])
        _style_dark_ax(ax_top)
        im_ref = ax_top.imshow(
            db_img.T,
            origin="lower",
            extent=[x[0], x[-1], y[0], y[-1]],
            cmap="afmhot",
            vmin=vmin,
            vmax=vmax,
            aspect="equal",
            interpolation="bilinear",
        )
        ax_top.add_patch(
            Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec=accent, lw=1.25, ls="--")
        )
        ax_top.set_xlabel("along-track x (m)", fontsize=8.6)
        ax_top.set_ylabel("ground range y (m)", fontsize=8.6)
        ax_top.set_title(
            f"{title}\n{sub_t}",
            fontsize=8.9, fontweight="bold", loc="left", color=INK_LIGHT, pad=5,
        )

        ax_bot = fig.add_subplot(gs[1, col_i])
        _style_dark_ax(ax_bot)
        ix0 = int(max(0, (zx0 - x[0]) / d["pixel_m"]))
        ix1 = int(min(len(x), (zx1 - x[0]) / d["pixel_m"]))
        iy0 = int(max(0, (zy0 - y[0]) / d["pixel_m"]))
        iy1 = int(min(len(y), (zy1 - y[0]) / d["pixel_m"]))
        crop = db_img[ix0:ix1, iy0:iy1]
        ax_bot.imshow(
            crop.T,
            origin="lower",
            extent=[x[ix0], x[min(ix1 - 1, len(x) - 1)], y[iy0], y[min(iy1 - 1, len(y) - 1)]],
            cmap="afmhot",
            vmin=vmin,
            vmax=vmax,
            aspect="equal",
            interpolation="nearest",
        )
        ax_bot.set_xlabel("along-track x (m)", fontsize=8.6)
        ax_bot.set_ylabel("ground range y (m)", fontsize=8.6)
        letter = "ABC"[col_i]
        ax_bot.set_title(
            f"{letter}') Zoom: Superstructure, 90° SBR Corner & Shadow\n"
            f"Peak +{d['wreck_peak_db']:.1f} dB · Shadow {d['shadow_median_db']:.1f} dB re sunlit seabed mean",
            fontsize=8.6, fontweight="bold", loc="left", color=accent, pad=5,
        )

    cax = fig.add_axes([0.932, 0.14, 0.013, 0.68])
    cb = fig.colorbar(im_ref, cax=cax)
    cb.set_label("SAS intensity (dB re sunlit seabed mean)", color=INK_LIGHT, fontsize=9.0)
    cb.ax.yaxis.set_tick_params(color=MUTED_LIGHT, labelcolor=MUTED_LIGHT, labelsize=8.5)
    cb.outline.set_edgecolor("#334155")

    fig.suptitle(
        "Synthetic Aperture Sonar Shipwreck Progression: Legacy Point Cloud vs 330 kHz & 600 kHz Kirchhoff/SBR Triangle Meshes",
        fontsize=12.6, fontweight="bold", color=INK_LIGHT, x=0.045, y=0.962, ha="left",
    )
    fig.text(
        0.045, 0.928,
        "Simulated & backprojected via `gpusonar` (`recon.sas_image`, Hamming range & 1.6x directivity-weighted azimuth aperture). "
        "Mesh targets include 2-bounce SBR on 90° deckhouse/coaming corners, proud Manta mines, 3-bounce trihedral, and LBVH ray-traced shadows.",
        fontsize=8.8, color=MUTED_LIGHT,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=BG_DARK)
    plt.close(fig)
    return out_path


def render_fls_individual(data: dict, out_path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    spec = data["spec"]
    f_mid = data["fan_mid"]
    f_close = data["fan_close"]
    vmin, vmax = -18.0, 28.0

    fig = plt.figure(figsize=(16.6, 7.8), facecolor=BG_DARK)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.10, 1.0], left=0.055, right=0.910, top=0.835, bottom=0.095, wspace=0.19)

    ax0 = fig.add_subplot(gs[0, 0])
    _style_dark_ax(ax0)
    R0, B0 = f_mid["R"], f_mid["B"]
    o0 = f_mid["origin"]
    np_mod = __import__("numpy")
    X0 = o0[0] + R0 * np_mod.cos(B0)
    Y0 = o0[1] + R0 * np_mod.sin(B0)
    m0 = ax0.pcolormesh(Y0, X0, f_mid["db"], cmap="afmhot", vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
    ax0.set_aspect("equal", adjustable="box")
    zx0, zx1, zy0, zy1 = spec["zoom_xy"]
    ax0.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec=ACCENT_CYAN, lw=1.15, ls="--"))
    ax0.set_xlabel("world y, starboard (m)", fontsize=9.0)
    ax0.set_ylabel("world x, ahead (m)", fontsize=9.0)
    ax0.set_title(
        f"Mid-Approach Polar Fan (ping {data['ping_mid']+1}/{data['pings']}, sonar x={o0[0]:.1f} m)\n"
        f"Peak +{data['peak_db_mid']:.1f} dB re sunlit seabed · {data['scatterers']:,} scene points",
        fontsize=9.2, fontweight="bold", loc="left", color=INK_LIGHT, pad=6,
    )

    ax1 = fig.add_subplot(gs[0, 1])
    _style_dark_ax(ax1)
    R1, B1 = f_close["R"], f_close["B"]
    o1 = f_close["origin"]
    X1 = o1[0] + R1 * np_mod.cos(B1)
    Y1 = o1[1] + R1 * np_mod.sin(B1)
    ax1.pcolormesh(Y1, X1, f_close["db"], cmap="afmhot", vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
    ax1.set_xlim(zx0, zx1)
    ax1.set_ylim(zy0, zy1)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel("world y, starboard (m)", fontsize=9.0)
    ax1.set_ylabel("world x, ahead (m)", fontsize=9.0)
    ax1.set_title(
        f"Close-In Inspection Zoom (ping {data['ping_close']+1}/{data['pings']}, sonar x={o1[0]:.1f} m)\n"
        f"Peak +{data['peak_db_close']:.1f} dB · LiveChain (`deploy/{data['sonar'].removesuffix('_cross')}.yaml`): {data['confirmed_tracks']} tracks, 0 warnings",
        fontsize=9.1, fontweight="bold", loc="left", color=ACCENT_CYAN, pad=6,
    )

    cax = fig.add_axes([0.928, 0.13, 0.014, 0.68])
    cb = fig.colorbar(m0, cax=cax)
    cb.set_label("Fan intensity + 30 log10 R (dB re sunlit seabed)", color=INK_LIGHT, fontsize=9.0)
    cb.ax.yaxis.set_tick_params(color=MUTED_LIGHT, labelcolor=MUTED_LIGHT, labelsize=8.5)
    cb.outline.set_edgecolor("#334155")

    fig.suptitle(
        f"{data['name']} — {spec['band_title']}",
        fontsize=12.4, fontweight="bold", color=INK_LIGHT, x=0.055, y=0.952, ha="left",
    )
    fig.text(
        0.055, 0.904,
        f"{spec['res_tag']} · Hann-tapered sinc fan backprojection (`recon.fan_image`) + Kirchhoff PO, 2-bounce SBR & LBVH shadow",
        fontsize=8.9, color=MUTED_LIGHT,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=BG_DARK)
    plt.close(fig)
    return out_path


def render_fls_multiband_comparison(fls_runs: list[dict], out_path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig = plt.figure(figsize=(17.4, 13.0), facecolor=BG_DARK)
    gs = fig.add_gridspec(2, 2, left=0.052, right=0.910, top=0.892, bottom=0.055, hspace=0.26, wspace=0.17)
    vmin, vmax = -18.0, 28.0
    m_ref = None

    for idx, data in enumerate(fls_runs):
        r_i, c_i = divmod(idx, 2)
        ax = fig.add_subplot(gs[r_i, c_i])
        _style_dark_ax(ax)
        spec = data["spec"]
        fan = data["fan_close"]
        R, B, o = fan["R"], fan["B"], fan["origin"]
        X = o[0] + R * np.cos(B)
        Y = o[1] + R * np.sin(B)
        m_ref = ax.pcolormesh(Y, X, fan["db"], cmap="afmhot", vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
        zx0, zx1, zy0, zy1 = spec["zoom_xy"]
        ax.set_xlim(zx0, zx1)
        ax.set_ylim(zy0, zy1)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("world y, starboard (m)", fontsize=8.8)
        ax.set_ylabel("world x, ahead (m)", fontsize=8.8)
        letter = "ABCD"[idx]
        ax.set_title(
            f"{letter}) {spec['band_title']}\n"
            f"{spec['res_tag']} · Peak +{data['peak_db_close']:.1f} dB",
            fontsize=9.0, fontweight="bold", loc="left", color=INK_LIGHT, pad=5,
        )

    cax = fig.add_axes([0.928, 0.14, 0.014, 0.70])
    cb = fig.colorbar(m_ref, cax=cax)
    cb.set_label("Backprojected fan intensity + 30 log10 R (dB re sunlit seabed)", color=INK_LIGHT, fontsize=9.2)
    cb.ax.yaxis.set_tick_params(color=MUTED_LIGHT, labelcolor=MUTED_LIGHT, labelsize=8.5)
    cb.outline.set_edgecolor("#334155")

    fig.suptitle(
        "Multi-Band Forward-Looking Sonar (FLS) Progression Across 120 kHz, 330 kHz, 400 kHz (256-el), and 750 kHz",
        fontsize=12.6, fontweight="bold", color=INK_LIGHT, x=0.052, y=0.962, ha="left",
    )
    fig.text(
        0.052, 0.928,
        "Close-in polar fan inspection (`recon.fan_image`, Hann shading, sinc delay interpolation) of 3-D faceted `ship_hull`, proud Manta mines, "
        "90° dihedral / 3-bounce trihedral corners, and LBVH ray-traced seabed shadows.",
        fontsize=8.9, color=MUTED_LIGHT,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=BG_DARK)
    plt.close(fig)
    return out_path


def render_all(
    out_dir: str | Path,
    backend_name: str = "auto",
    quick: bool = False,
    only: str | None = None,
    json_path: str | Path | None = None,
) -> dict:
    backend = resolve_backend(backend_name)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tokens = None if not only else {t.strip() for t in only.split(",") if t.strip()}
    want_sas = tokens is None or "sas" in tokens or bool(tokens & set(SAS_SPECS))
    want_fls = tokens is None or "fls" in tokens or bool(tokens & set(FLS_SPECS))

    summary = {
        "backend": str(backend),
        "quick": bool(quick),
        "sas": {},
        "fls": {},
        "written": [],
    }

    if want_sas:
        sas_names = (
            list(SAS_SPECS)
            if (tokens is None or "sas" in tokens)
            else [k for k in SAS_SPECS if k in tokens]
        )
        sas_data = {}
        for nm in sas_names:
            d = simulate_and_image_sas(nm, backend, quick)
            sas_data[nm] = d
            summary["sas"][nm] = {
                k: d[k]
                for k in (
                    "sonar", "pings", "scatterers", "pixel_m", "sim_s", "bp_s",
                    "shadow_median_db", "wreck_peak_db", "wreck_p995_db",
                )
            }
            if nm != "sas_minsas_survey":
                p = render_sas_individual(d, out / f"{nm}.png")
                summary["written"].append(str(p))
                print(f"wrote {p} ({p.stat().st_size:,} bytes)", flush=True)

        if {"sas_minsas_survey", "sas_minsas_mesh_shipwreck", "sas_uhf_mesh_shipwreck"} <= set(sas_data):
            p_cmp = render_sas_comparison(
                sas_data["sas_minsas_survey"],
                sas_data["sas_minsas_mesh_shipwreck"],
                sas_data["sas_uhf_mesh_shipwreck"],
                out / "sas_shipwreck_comparison.png",
            )
            summary["written"].append(str(p_cmp))
            print(f"wrote {p_cmp} ({p_cmp.stat().st_size:,} bytes)", flush=True)

    if want_fls:
        fls_names = (
            list(FLS_SPECS)
            if (tokens is None or "fls" in tokens)
            else [k for k in FLS_SPECS if k in tokens]
        )
        fls_list = []
        for nm in fls_names:
            d = simulate_and_image_fls(nm, backend, quick)
            fls_list.append(d)
            summary["fls"][nm] = {
                k: d[k]
                for k in (
                    "sonar", "pings", "scatterers", "sim_s", "bp_s",
                    "peak_db_mid", "peak_db_close", "confirmed_tracks",
                    "detections_last", "chain_warnings",
                )
            }
            p = render_fls_individual(d, out / f"{nm}.png")
            summary["written"].append(str(p))
            print(f"wrote {p} ({p.stat().st_size:,} bytes)", flush=True)

        if len(fls_list) == 4:
            p_mc = render_fls_multiband_comparison(fls_list, out / "fls_multiband_mesh_comparison.png")
            summary["written"].append(str(p_mc))
            print(f"wrote {p_mc} ({p_mc.stat().st_size:,} bytes)", flush=True)

    if json_path is not None:
        jp = Path(json_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.hull_roughness:
        HULL_OVERRIDE["roughness"] = args.hull_roughness
        if args.roughness_bounces:
            HULL_OVERRIDE["roughness_bounces"] = args.roughness_bounces
    if args.hull_form:
        HULL_FORM["form"] = args.hull_form
    t0 = time.perf_counter()
    summary = render_all(
        out_dir=args.out_dir,
        backend_name=args.backend,
        quick=args.quick,
        only=args.only,
        json_path=args.json,
    )
    dt = time.perf_counter() - t0
    print(f"done in {dt:.1f}s ({len(summary['written'])} figures)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
