#!/usr/bin/env python3
"""Static 3-D beam + scene perspective visualization for every scenario (`docs/figures/scenes/<name>_3d.png`).

For each scenario in `configs/scenarios/*.yaml`, builds the scenario's resolved geometry, boundaries, 3-D bathymetry
or planes, and real 3-D element positions at the viewed ping (`viz.trace.static_trace`, `viz.scene3d.enrich`) and
renders a three-panel figure:

  1. 3-D scene, multipath & volumetric beam in situ: sea surface, seabed (flat, range-dependent section, tilted/wall
     planes, sediment interface, or 3-D relief grid), vertical depth drop-lines from ownship and targets, 3-D direct,
     surface-bounce and bottom-bounce (or refracted) paths to the primary target, moving-target trajectory vectors,
     ownship track, horizontal scan sector, and the steered 3-D volumetric receive beam surface `B(az, el)` (-35 to
     0 dB) plus directional projector lobe;
  2. 3-D array geometry & true-angle polar lobe: real hydrophone lever arms (coloured by row) and projector in
     metres, with the un-exaggerated 3-D volumetric beam pattern;
  3. 2-D azimuth x elevation beam pattern `B(az, el)` (dB) with the -3 dB contour and measured Az x El beamwidths.

    PYTHONPATH=python python3 tools/scenario_beams_3d.py                  # every scenario -> docs/figures/scenes/<name>_3d.png
    PYTHONPATH=python python3 tools/scenario_beams_3d.py --only popoto_12km,flank_seamount_3d
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import cm  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from gpusonar.config import list_configs  # noqa: E402
from gpusonar.viz import scene3d  # noqa: E402
from gpusonar.viz import trace as tr  # noqa: E402

SURFACE_BG = "#fcfcfb"
INK = "#181816"
MUTED = "#585753"
ROW_COLOURS = ["#1d1d1b", "#c2185b", "#00838f", "#7b5e00", "#5e35b1"]


def _elem_basis(bore: np.ndarray, down: np.ndarray):
    b = np.asarray(bore, dtype=float)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    rf = np.asarray(down, dtype=float)
    rf = rf / max(float(np.linalg.norm(rf)), 1e-12)
    if abs(float(rf @ b)) > 0.999:
        r2 = np.array([1.0, 0.0, 0.0])
        az = r2 - b * float(r2 @ b)
        az = az / max(float(np.linalg.norm(az)), 1e-12)
        el = np.cross(b, az)
    else:
        el = rf - b * float(rf @ b)
        el = el / max(float(np.linalg.norm(el)), 1e-12)
        az = np.cross(el, b)
    return b, az, el


def _separable_sinc_power(u: np.ndarray, bore, down, bw_az_deg, bw_el_deg) -> np.ndarray:
    """Power directivity of a baffled element/projector on unit vectors `u` [..., 3] (matches sim/reverb.py)."""
    has_az = bw_az_deg is not None and np.isfinite(bw_az_deg)
    has_el = bw_el_deg is not None and np.isfinite(bw_el_deg)
    if not (has_az or has_el):
        return np.ones(u.shape[:-1], dtype=float)
    b, az, el = _elem_basis(bore, down)
    front = u @ b
    g = np.ones(u.shape[:-1], dtype=float)
    if has_az:
        g = g * np.sinc(0.886 * (u @ az) / np.radians(float(bw_az_deg)))
    if has_el:
        g = g * np.sinc(0.886 * (u @ el) / np.radians(float(bw_el_deg)))
    return np.where(front > 0.0, g * g, 0.0)


def _rx_weights(hydrophones: np.ndarray, ref: np.ndarray, axis: np.ndarray, window: str | None) -> np.ndarray:
    n = len(hydrophones)
    if n <= 2 or window != "hann":
        return np.ones(n, dtype=float)
    x = (hydrophones - ref) @ axis
    order = np.argsort(x)
    w = np.empty(n, dtype=float)
    w[order] = np.hanning(n + 2)[1:-1]
    return w


def _choose_steer_deg(trace: dict) -> float:
    beams = trace.get("beams") or {}
    b_cfg = (beams.get("chain") or {}).get("bearings_deg")
    if not b_cfg or len(trace["sonar"]["hydrophones"]) <= 1:
        return 0.0
    b0, b1 = float(b_cfg[0]), float(b_cfg[1])
    targets = trace.get("targets") or []
    if not targets:
        return float(np.clip(0.0, b0, b1))
    ref = np.mean(trace["sonar"]["hydrophones"], axis=0)
    broad = np.asarray(beams["broadside"], dtype=float)
    axis = np.asarray(beams["axis"], dtype=float)
    d = np.asarray(targets[0]["position"], dtype=float) - ref
    horiz = np.array([d[0], d[1], 0.0])
    if np.linalg.norm(horiz) < 1e-6:
        return float(np.clip(0.0, b0, b1))
    ang = float(np.degrees(np.arctan2(horiz @ axis, horiz @ broad)))
    if b0 <= ang <= b1:
        return ang
    return float(np.clip(0.0, b0, b1))


def _eval_rx_pattern(u: np.ndarray, hydrophones: np.ndarray, ref: np.ndarray, beams: dict, steer_deg: float) -> np.ndarray:
    """Evaluate 3-D RX steered power pattern (normalized to peak = 1) on unit vectors `u` [..., 3] in world NED."""
    n = len(hydrophones)
    broad = np.asarray(beams["broadside"], dtype=float)
    axis = np.asarray(beams["axis"], dtype=float)
    eb = np.asarray(beams.get("element_boresight") or broad, dtype=float)
    edown = np.asarray(beams.get("element_down") or [0.0, 0.0, 1.0], dtype=float)
    elem = _separable_sinc_power(u, eb, edown, beams.get("element_beamwidth_az_deg"), beams.get("element_beamwidth_el_deg"))
    if n <= 1:
        m = float(np.max(elem))
        return elem / m if m > 0 else elem
    lam = max(float(beams.get("wavelength") or 0.2), 1e-6)
    k_wave = 2.0 * np.pi / lam
    s = np.radians(steer_deg)
    if abs(eb[2]) > 0.99:
        u0 = np.array([np.sin(s) * axis[0], np.sin(s) * axis[1], np.cos(s) * np.sign(eb[2])], dtype=float)
    else:
        u0 = np.array([np.cos(s) * broad[0] + np.sin(s) * axis[0], np.cos(s) * broad[1] + np.sin(s) * axis[1], 0.0], dtype=float)
    dh = hydrophones - ref
    w = _rx_weights(hydrophones, ref, axis, (beams.get("chain") or {}).get("window"))
    phase = k_wave * ((u - u0) @ dh.T)
    af = np.abs(np.exp(1j * phase) @ w) ** 2
    p = af * elem
    m = float(np.max(p))
    return p / m if m > 0 else p


def _width_3db(angles_deg: np.ndarray, db_1d: np.ndarray) -> float | None:
    """-3 dB full width in degrees on a 1-D cut, or None if the cut never drops below -3 dB (omnidirectional)."""
    if np.min(db_1d) > -3.0:
        return None
    i0 = int(np.argmax(db_1d))
    lo = i0
    while lo > 0 and db_1d[lo] > -3.0:
        lo -= 1
    hi = i0
    while hi < len(db_1d) - 1 and db_1d[hi] > -3.0:
        hi += 1
    return float(angles_deg[hi] - angles_deg[lo])


def _is_line(hydrophones: np.ndarray, tol_m: float = 1.0e-3) -> bool:
    """True when every hydrophone lies on one straight line (within tol_m): such an array forms conical beams and has
    no elevation resolution of its own."""
    h = np.asarray(hydrophones, dtype=float)
    if len(h) <= 2:
        return True
    sv = np.linalg.svd(h - h.mean(axis=0), compute_uv=False)
    return bool(sv[1] / np.sqrt(len(h)) < tol_m)


def rx_3db_widths(hydrophones, ref, beams: dict, steer_deg: float, look_fwd, look_right, look_down,
                  step_deg: float = 0.01) -> tuple[float | None, float | None]:
    """-3 dB full widths (deg) of the steered receive beam: azimuth on the horizontal cut (elevation 0, the plane the
    bearings are steered in), elevation on the vertical cut through the azimuth of that cut's peak. A line array has
    no elevation resolution (its beam is a cone about the array axis): its elevation width is the element's own, or None
    for an omnidirectional element. Fine 1-D cuts of the same
    pattern the panel draws (_eval_rx_pattern), not the 1-degree map (ours)."""
    hyd = np.asarray(hydrophones, dtype=float)
    fwd, right, down = (np.asarray(v, dtype=float) for v in (look_fwd, look_right, look_down))
    az = np.arange(-90.0, 90.0 + step_deg / 2, step_deg)
    a = np.radians(az)
    u_az = np.cos(a)[:, None] * fwd + np.sin(a)[:, None] * right
    db_az = 10.0 * np.log10(np.maximum(_eval_rx_pattern(u_az, hyd, ref, beams, steer_deg), 1e-12))
    bw_az = _width_3db(az, db_az)
    a0 = np.radians(az[int(np.argmax(db_az))])
    el = np.arange(-60.0, 60.0 + step_deg / 2, step_deg)
    e = np.radians(el)
    h0 = np.cos(a0) * fwd + np.sin(a0) * right
    u_el = np.cos(e)[:, None] * h0 + np.sin(e)[:, None] * down
    if len(hyd) > 1 and _is_line(hyd):
        # The array factor of a line is constant on its cone; the vertical width is the element's alone, if it has one.
        broad = np.asarray(beams["broadside"], dtype=float)
        p_el = _separable_sinc_power(u_el, np.asarray(beams.get("element_boresight") or broad, dtype=float),
                                     np.asarray(beams.get("element_down") or [0.0, 0.0, 1.0], dtype=float),
                                     beams.get("element_beamwidth_az_deg"), beams.get("element_beamwidth_el_deg"))
        p_el = p_el / max(float(p_el.max()), 1e-300)
        return bw_az, _width_3db(el, 10.0 * np.log10(np.maximum(p_el, 1e-12)))
    db_el = 10.0 * np.log10(np.maximum(_eval_rx_pattern(u_el, hyd, ref, beams, steer_deg), 1e-12))
    return bw_az, _width_3db(el, db_el)


def rx_3db_label(bw_az: float | None, bw_el: float | None, line_array: bool, window: str | None, freq_hz: float) -> str:
    """Title of the azimuth x elevation panel."""
    az_s = f"{bw_az:.2g} deg" if bw_az is not None and bw_az < 1.0 else (f"{bw_az:.1f} deg" if bw_az is not None else "omni")
    if line_array:
        el_s = (f"{bw_el:.1f} deg el (element only; line array: no el resolution)" if bw_el is not None
                else "no el resolution (line array: conical beam)")
    elif bw_el is not None:
        el_s = f"{bw_el:.1f} deg el"
    else:
        el_s = "omni el"
    return f"RX -3 dB ({window or 'uniform'}, {freq_hz / 1e3:.4g} kHz): {az_s} az x\n{el_s}"


def _make_bed_depth_fn(env: dict, s3: dict, proj: np.ndarray):
    """Callable `(x, y) -> z_bed` for the scenario's seabed/interface, or None if no bottom is modelled."""
    if s3.get("bed_grid"):
        bg = s3["bed_grid"]
        gx = np.asarray(bg["x"], dtype=float)
        gy = np.asarray(bg["y"], dtype=float)
        gz = np.asarray(bg["z"], dtype=float)

        def _grid_z(x, y):
            ix = int(np.clip(np.searchsorted(gx, float(x)), 0, len(gx) - 1))
            iy = int(np.clip(np.searchsorted(gy, float(y)), 0, len(gy) - 1))
            return float(gz[iy, ix])

        return _grid_z
    if env.get("bathymetry") and len(env["bathymetry"]) > 1:
        prof = np.asarray(env["bathymetry"], dtype=float)
        return lambda x, y: float(np.interp(np.hypot(float(x) - proj[0], float(y) - proj[1]), prof[:, 0], prof[:, 1]))
    if env.get("planes"):
        for pl in env["planes"]:
            if pl["kind"] == "bottom":
                nrm = np.asarray(pl["normal"], dtype=float)
                q = np.asarray(pl["point"], dtype=float)
                if abs(nrm[2]) > 0.5:
                    return lambda x, y, _n=nrm, _q=q: float(_q[2] - (_n[0] * (float(x) - _q[0]) + _n[1] * (float(y) - _q[1])) / _n[2])
    if env.get("interface"):
        zi = float(env["interface"]["z"])
        return lambda x, y: zi
    if env.get("bottom_z") is not None:
        zb = float(env["bottom_z"])
        return lambda x, y: zb
    if env.get("bottom_z_site") is not None:
        zbs = float(env["bottom_z_site"])
        return lambda x, y: zbs
    return None


def _save_quantized(fig, path: str, colors: int = 128) -> int:
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=96, facecolor=SURFACE_BG)
    buf.seek(0)
    im = Image.open(buf).convert("RGB").quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    im.save(path, format="PNG", optimize=True)
    return os.path.getsize(path)


def render_scenario_3d(name: str, out_path: str) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trace = tr.static_trace(name)
        scene3d.enrich(trace, name, bellhop3d=False)

    sonar_d = trace["sonar"]
    env = trace["environment"]
    s3 = trace.get("scene3d") or {}
    beams = trace["beams"]
    hyd = np.asarray(sonar_d["hydrophones"], dtype=float)
    proj = np.asarray(sonar_d["projector"], dtype=float)
    ref = hyd.mean(axis=0)
    targets = trace.get("targets") or []
    oneway = trace.get("oneway") or []
    motion = s3.get("motion") or {}

    steer_deg = _choose_steer_deg(trace)

    # Spherical grid in world NED for 3-D volumetric polar surface.
    n_el, n_az = 45, 90
    el_g = np.linspace(-0.5 * np.pi, 0.5 * np.pi, n_el)
    az_g = np.linspace(-np.pi, np.pi, n_az)
    EL, AZ = np.meshgrid(el_g, az_g, indexing="ij")
    U_sphere = np.stack([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)], axis=-1)
    P_sphere = _eval_rx_pattern(U_sphere, hyd, ref, beams, steer_deg)
    DB_sphere = 10.0 * np.log10(np.maximum(P_sphere, 1e-12))
    FRAC_sphere = np.clip((DB_sphere + 35.0) / 35.0, 0.0, 1.0)

    # Local array-frame (azimuth from look, elevation positive down) 2-D grid for -3 dB measurement & heatmap.
    broad = np.asarray(beams["broadside"], dtype=float)
    axis = np.asarray(beams["axis"], dtype=float)
    eb = np.asarray(beams.get("element_boresight") or broad, dtype=float)
    if abs(eb[2]) > 0.99:
        look_fwd = np.array([0.0, 0.0, np.sign(eb[2])], dtype=float)
        look_right = axis / max(float(np.linalg.norm(axis)), 1e-12)
        look_down = np.cross(look_fwd, look_right)
    else:
        look_fwd = broad / max(float(np.linalg.norm(broad)), 1e-12)
        look_right = axis / max(float(np.linalg.norm(axis)), 1e-12)
        look_down = np.array([0.0, 0.0, 1.0], dtype=float)

    az_loc = np.linspace(-90.0, 90.0, 181)
    el_loc = np.linspace(-60.0, 60.0, 121)
    EL2, AZ2 = np.meshgrid(np.radians(el_loc), np.radians(az_loc), indexing="ij")
    U_loc = (np.cos(EL2)[..., None] * np.cos(AZ2)[..., None] * look_fwd
             + np.cos(EL2)[..., None] * np.sin(AZ2)[..., None] * look_right
             + np.sin(EL2)[..., None] * look_down)
    P_loc = _eval_rx_pattern(U_loc, hyd, ref, beams, steer_deg)
    DB_loc = 10.0 * np.log10(np.maximum(P_loc, 1e-12))
    bw_az_3db, bw_el_3db = rx_3db_widths(hyd, ref, beams, steer_deg, look_fwd, look_right, look_down)

    # Optional projector 2-D cut & 3-D lobe.
    proj_cfg = beams.get("projector")
    DB_proj_loc = None
    FRAC_proj = None
    if proj_cfg and (proj_cfg.get("beamwidth_az_deg") or proj_cfg.get("beamwidth_el_deg")):
        edown = np.asarray(beams.get("element_down") or [0.0, 0.0, 1.0], dtype=float)
        P_tx_s = _separable_sinc_power(U_sphere, proj_cfg["boresight"], edown,
                                       proj_cfg.get("beamwidth_az_deg"), proj_cfg.get("beamwidth_el_deg"))
        FRAC_proj = np.clip((10.0 * np.log10(np.maximum(P_tx_s, 1e-12)) + 35.0) / 35.0, 0.0, 1.0)
        P_tx_l = _separable_sinc_power(U_loc, proj_cfg["boresight"], edown,
                                       proj_cfg.get("beamwidth_az_deg"), proj_cfg.get("beamwidth_el_deg"))
        DB_proj_loc = 10.0 * np.log10(np.maximum(P_tx_l, 1e-12))

    # Scene bounding box (including moving target trajectories when present).
    all_pts = [proj, *hyd, *(np.asarray(t["position"], float) for t in targets),
               *(np.asarray(o["position"], float) for o in oneway)]
    if motion.get("track"):
        all_pts.extend(np.asarray(p, float) for p in motion["track"])
    if motion.get("moving") and motion.get("targets"):
        for mtr in motion["targets"]:
            if mtr:
                all_pts.extend(np.asarray(p, float) for p in mtr)
    pts_arr = np.array(all_pts, dtype=float)
    box = s3.get("box")
    if not box:
        span0 = max(float(np.ptp(pts_arr[:, 0])), float(np.ptp(pts_arr[:, 1])), 10.0)
        m = 0.15 * span0
        box = [float(pts_arr[:, 0].min() - m), float(pts_arr[:, 0].max() + m),
               float(pts_arr[:, 1].min() - m), float(pts_arr[:, 1].max() + m)]
    x0, x1, y0, y1 = (float(v) for v in box)
    wx, wy = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    h_span = max(wx, wy, 1.0)
    use_km = h_span > 2000.0
    k = 1e-3 if use_km else 1.0
    unit = "km" if use_km else "m"

    has_surface = trace["tier"] not in ("free_field", "sediment") and env.get("surface_z") is not None
    z_surf = float(env.get("surface_z") if env.get("surface_z") is not None else 0.0)
    z_bed = env.get("bottom_z") if env.get("bottom_z") is not None else env.get("bottom_z_site")
    if s3.get("bed_grid"):
        z_bed = max(float(np.max(s3["bed_grid"]["z"])), float(z_bed or 0.0))
    z_top = min(z_surf if trace["tier"] != "sediment" else float(pts_arr[:, 2].min()), float(pts_arr[:, 2].min()))
    z_bot = max(float(z_bed) if z_bed is not None else 0.0, float(pts_arr[:, 2].max()), z_top + 2.0)
    if z_bot - z_top < 2.0:
        z_bot = z_top + 2.0
    z_span = z_bot - z_top
    bed_fn = _make_bed_depth_fn(env, s3, proj)
    has_prop_bed = bed_fn is not None and trace["tier"] != "free_field" and (
        env.get("bottom_z") is not None or s3.get("bed_grid") is not None or env.get("bathymetry") is not None
        or env.get("planes") is not None or env.get("interface") is not None
    )

    # --- Figure layout: Left 3-D scene + Top-Right 3-D array/lobe + Bottom-Right Az x El map ---
    # right=0.945 prevents any right-edge clipping of the "dB" colorbar label.
    fig = plt.figure(figsize=(12.8, 5.4), facecolor=SURFACE_BG)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.52, 1.0], height_ratios=[1.05, 0.95],
                          left=0.03, right=0.945, bottom=0.09, top=0.88, wspace=0.18, hspace=0.34)
    ax3 = fig.add_subplot(gs[:, 0], projection="3d", facecolor=SURFACE_BG)
    ax_arr = fig.add_subplot(gs[0, 1], projection="3d", facecolor=SURFACE_BG)
    ax_map = fig.add_subplot(gs[1, 1], facecolor=SURFACE_BG)

    # --- Panel 1: 3-D Scene + Multipath + In-Situ Volumetric Beam Lobe ---
    Xg_s, Yg_s = np.meshgrid(np.linspace(x0, x1, 14), np.linspace(y0, y1, 14), indexing="ij")
    if has_surface:
        ax3.plot_surface(Yg_s * k, Xg_s * k, np.full_like(Xg_s, z_surf), color="#3d8fd6", alpha=0.12, shade=False)
        ax3.plot_wireframe(Yg_s * k, Xg_s * k, np.full_like(Xg_s, z_surf), color="#3d8fd6", alpha=0.22, lw=0.4, rstride=3, cstride=3)

    if s3.get("bed_grid"):
        bg = s3["bed_grid"]
        Xb, Yb = np.meshgrid(np.asarray(bg["x"], float), np.asarray(bg["y"], float))
        Zb = np.asarray(bg["z"], float)
        ax3.plot_surface(Yb * k, Xb * k, Zb, cmap="copper_r", alpha=0.58, linewidth=0.2, edgecolor="#6b4518", antialiased=True)
    elif env.get("bathymetry") and len(env["bathymetry"]) > 1:
        prof = np.asarray(env["bathymetry"], float)
        Xb, Yb = np.meshgrid(np.linspace(x0, x1, 36), np.linspace(y0, y1, 36), indexing="ij")
        Rb = np.hypot(Xb - proj[0], Yb - proj[1])
        Zb = np.interp(Rb, prof[:, 0], prof[:, 1])
        ax3.plot_surface(Yb * k, Xb * k, Zb, cmap="copper_r", alpha=0.55, linewidth=0.2, edgecolor="#6b4518")
    elif env.get("planes"):
        for pl in env["planes"]:
            if pl["kind"] == "surface":
                continue
            nrm = np.asarray(pl["normal"], float)
            q = np.asarray(pl["point"], float)
            if abs(nrm[2]) > 0.5:
                Zb = q[2] - (nrm[0] * (Xg_s - q[0]) + nrm[1] * (Yg_s - q[1])) / nrm[2]
                Zb = np.clip(Zb, z_top - 0.1 * z_span, z_bot + 0.2 * z_span)
                ax3.plot_surface(Yg_s * k, Xg_s * k, Zb, color="#c9a467", alpha=0.45, shade=True)
            else:
                t_vec = np.array([-nrm[1], nrm[0]])
                t_vec /= max(float(np.linalg.norm(t_vec)), 1e-12)
                corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
                s_vals = (corners - q[:2]) @ t_vec
                s0, s1 = float(s_vals.min()), float(s_vals.max())
                verts = [[(q[1] + s0 * t_vec[1]) * k, (q[0] + s0 * t_vec[0]) * k, z_top],
                         [(q[1] + s1 * t_vec[1]) * k, (q[0] + s1 * t_vec[0]) * k, z_top],
                         [(q[1] + s1 * t_vec[1]) * k, (q[0] + s1 * t_vec[0]) * k, z_bot],
                         [(q[1] + s0 * t_vec[1]) * k, (q[0] + s0 * t_vec[0]) * k, z_bot]]
                ax3.add_collection3d(Poly3DCollection([verts], facecolors="#8a8f96", edgecolors="#3d4148", linewidths=0.7, alpha=0.28))
    elif env.get("interface"):
        zi = float(env["interface"]["z"])
        ax3.plot_surface(Yg_s * k, Xg_s * k, np.full_like(Xg_s, zi), color="#b98a46", alpha=0.35, shade=False)
    elif env.get("bottom_z") is not None:
        zb = float(env["bottom_z"])
        ax3.plot_surface(Yg_s * k, Xg_s * k, np.full_like(Xg_s, zb), color="#c9a467", alpha=0.42, shade=False)
        ax3.plot_wireframe(Yg_s * k, Xg_s * k, np.full_like(Xg_s, zb), color="#7d5427", alpha=0.22, lw=0.4, rstride=3, cstride=3)

    # Helper: subtle vertical plumb/drop-lines from any 3-D point to seabed and/or surface.
    def _plumb(pt3, col="#4a4946"):
        if bed_fn is not None:
            zb_loc = float(np.clip(bed_fn(pt3[0], pt3[1]), z_top, z_bot))
            ax3.plot([pt3[1] * k, pt3[1] * k], [pt3[0] * k, pt3[0] * k], [pt3[2], zb_loc],
                     color=col, ls=":", lw=0.65, alpha=0.45)
            ax3.scatter([pt3[1] * k], [pt3[0] * k], [zb_loc], color=col, s=7, alpha=0.35, depthshade=False)
        elif has_surface:
            ax3.plot([pt3[1] * k, pt3[1] * k], [pt3[0] * k, pt3[0] * k], [z_surf, pt3[2]],
                     color=col, ls=":", lw=0.65, alpha=0.42)

    _plumb(ref, INK)

    # Primary target (or primary one-way source) 3-D specular surface & bottom bounce paths.
    prim_pt = (np.asarray(targets[0]["position"], float) if targets
               else (np.asarray(oneway[0]["position"], float) if oneway else None))
    if prim_pt is not None and trace["tier"] != "free_field":
        if has_surface:
            d0 = max(float(ref[2] - z_surf), 0.0)
            d1 = max(float(prim_pt[2] - z_surf), 0.0)
            fs = d0 / max(d0 + d1, 1e-9)
            sp = np.array([ref[0] + fs * (prim_pt[0] - ref[0]), ref[1] + fs * (prim_pt[1] - ref[1]), z_surf])
            ax3.plot([ref[1] * k, sp[1] * k, prim_pt[1] * k], [ref[0] * k, sp[0] * k, prim_pt[0] * k],
                     [ref[2], sp[2], prim_pt[2]], color="#1f77b4", ls="--", lw=1.0, alpha=0.62)
            ax3.scatter([sp[1] * k], [sp[0] * k], [sp[2]], color="#1f77b4", s=14, alpha=0.75, depthshade=False)
        if has_prop_bed and trace["tier"] != "sediment":
            xm, ym = 0.5 * (ref[0] + prim_pt[0]), 0.5 * (ref[1] + prim_pt[1])
            zbm = bed_fn(xm, ym)
            h0 = max(float(zbm - ref[2]), 0.0)
            h1 = max(float(zbm - prim_pt[2]), 0.0)
            fb = h0 / max(h0 + h1, 1e-9) if (h0 + h1) > 1e-6 else 0.5
            bx = ref[0] + fb * (prim_pt[0] - ref[0])
            by = ref[1] + fb * (prim_pt[1] - ref[1])
            bz = float(np.clip(bed_fn(bx, by), z_top, z_bot))
            ax3.plot([ref[1] * k, by * k, prim_pt[1] * k], [ref[0] * k, bx * k, prim_pt[0] * k],
                     [ref[2], bz, prim_pt[2]], color="#9c640c", ls="--", lw=1.0, alpha=0.62)
            ax3.scatter([by * k], [bx * k], [bz], color="#9c640c", s=14, alpha=0.75, depthshade=False)
        elif trace["tier"] == "sediment" and env.get("interface"):
            zi = float(env["interface"]["z"])
            if prim_pt[2] > zi > ref[2]:
                fi = (zi - ref[2]) / max(prim_pt[2] - ref[2], 1e-9)
                ix, iy = ref[0] + fi * (prim_pt[0] - ref[0]), ref[1] + fi * (prim_pt[1] - ref[1])
                ax3.plot([ref[1] * k, iy * k, prim_pt[1] * k], [ref[0] * k, ix * k, prim_pt[0] * k],
                         [ref[2], zi, prim_pt[2]], color="#9c640c", ls="--", lw=1.1, alpha=0.7)

    # Helper to clip a horizontal ray `ref[:2] + r * d_xy` to the scene box `[x0..x1, y0..y1]`.
    def _clip_ray_r(dx_u: float, dy_u: float, r_max: float) -> float:
        r_lim = r_max
        if abs(dx_u) > 1e-9:
            tx_b = ((x1 if dx_u > 0 else x0) - ref[0]) / dx_u
            if tx_b > 0:
                r_lim = min(r_lim, tx_b * 0.985)
        if abs(dy_u) > 1e-9:
            ty_b = ((y1 if dy_u > 0 else y0) - ref[1]) / dy_u
            if ty_b > 0:
                r_lim = min(r_lim, ty_b * 0.985)
        return max(r_lim, 0.05 * h_span)

    # Formed multi-beam horizontal scan bank + active steered -3 dB beam corridor reaching target range.
    b_cfg = (beams.get("chain") or {}).get("bearings_deg")
    n_formed = 0
    r_tgts = [float(np.hypot(t["position"][0] - ref[0], t["position"][1] - ref[1])) for t in targets]
    r_reach = max(r_tgts + [0.72 * h_span]) * 1.04
    if b_cfg and len(hyd) > 1:
        b0_d, b1_d = float(b_cfg[0]), float(b_cfg[1])
        b_step = float(b_cfg[2]) if len(b_cfg) >= 3 and float(b_cfg[2]) > 0 else 1.0
        n_formed = max(int(round((b1_d - b0_d) / b_step)) + 1, 2)
        angs = np.radians(np.linspace(b0_d, b1_d, 49))
        arc_pts = []
        for a in angs:
            dx_u = float(np.cos(a) * broad[0] + np.sin(a) * axis[0])
            dy_u = float(np.cos(a) * broad[1] + np.sin(a) * axis[1])
            rr = _clip_ray_r(dx_u, dy_u, r_reach)
            arc_pts.append([ref[0] + rr * dx_u, ref[1] + rr * dy_u, ref[2]])
        arc_arr = np.asarray(arc_pts, float)
        # Translucent cyan wedge representing the simultaneous multi-beam scan bank
        fan_verts = [[ref[1] * k, ref[0] * k, ref[2]]] + [[p[1] * k, p[0] * k, p[2]] for p in arc_arr]
        ax3.add_collection3d(Poly3DCollection([fan_verts], facecolors="#0ea5e9", edgecolors="none", alpha=0.12))
        ax3.plot(arc_arr[:, 1] * k, arc_arr[:, 0] * k, arc_arr[:, 2], color="#0284c7", lw=1.0, ls="--", alpha=0.72)
        # Representative formed-beam spokes across the sector (~13 spokes)
        n_spokes = min(n_formed, 13)
        for a_sp in np.radians(np.linspace(b0_d, b1_d, n_spokes)):
            dx_u = float(np.cos(a_sp) * broad[0] + np.sin(a_sp) * axis[0])
            dy_u = float(np.cos(a_sp) * broad[1] * 1.0 + np.sin(a_sp) * axis[1])
            rr = _clip_ray_r(dx_u, dy_u, r_reach)
            is_edge = abs(np.degrees(a_sp) - b0_d) < 1e-3 or abs(np.degrees(a_sp) - b1_d) < 1e-3
            ax3.plot([ref[1] * k, (ref[1] + rr * dy_u) * k],
                     [ref[0] * k, (ref[0] + rr * dx_u) * k],
                     [ref[2], ref[2]],
                     color="#0284c7", lw=0.95 if is_edge else 0.55,
                     ls="-" if is_edge else ":", alpha=0.65 if is_edge else 0.38)
        # Highlighted 3-D -3 dB horizontal wedge + vertical elevation slice of the active beam steered at `steer_deg`
        half_bw = 0.5 * (bw_az_3db if bw_az_3db is not None else 4.0)
        # Slope along `steer_deg` toward `prim_pt`'s depth when `prim_pt` falls inside the vertical -3 dB beam
        slope_z = 0.0
        if prim_pt is not None:
            r_prim = float(np.hypot(prim_pt[0] - ref[0], prim_pt[1] - ref[1]))
            if r_prim > 1e-3:
                el_prim_deg = float(np.degrees(np.arctan2(prim_pt[2] - ref[2], r_prim)))
                if bw_el_3db is None or abs(el_prim_deg) <= max(0.6 * bw_el_3db, 15.0):
                    slope_z = float((prim_pt[2] - ref[2]) / r_prim)
        st_angs = np.radians(np.linspace(max(b0_d, steer_deg - half_bw), min(b1_d, steer_deg + half_bw), 11))
        st_pts = []
        for a_s in st_angs:
            dx_u = float(np.cos(a_s) * broad[0] + np.sin(a_s) * axis[0])
            dy_u = float(np.cos(a_s) * broad[1] + np.sin(a_s) * axis[1])
            rr = _clip_ray_r(dx_u, dy_u, r_reach)
            zz = float(np.clip(ref[2] + rr * slope_z, z_top, z_bot))
            st_pts.append([ref[0] + rr * dx_u, ref[1] + rr * dy_u, zz])
        if len(st_pts) >= 2:
            st_verts = [[ref[1] * k, ref[0] * k, ref[2]]] + [[p[1] * k, p[0] * k, p[2]] for p in st_pts]
            ax3.add_collection3d(Poly3DCollection([st_verts], facecolors="#f59e0b", edgecolors="#d97706",
                                                  linewidths=0.65, alpha=0.28))
        # Vertical -3 dB elevation curtain along `steer_deg` (full water column for 1-row omni-el; focused cone for 3-row/FLS/SAS)
        a_c = np.radians(steer_deg)
        dxc = float(np.cos(a_c) * broad[0] + np.sin(a_c) * axis[0])
        dyc = float(np.cos(a_c) * broad[1] + np.sin(a_c) * axis[1])
        rr_c = _clip_ray_r(dxc, dyc, r_reach)
        if bw_el_3db is None:
            z_hi_end, z_lo_end = z_top, z_bot
        else:
            half_el_r = np.radians(0.5 * bw_el_3db)
            el_c_r = np.arctan(slope_z)
            z_hi_end = float(np.clip(ref[2] + rr_c * np.tan(el_c_r - half_el_r), z_top, z_bot))
            z_lo_end = float(np.clip(ref[2] + rr_c * np.tan(el_c_r + half_el_r), z_top, z_bot))
        if abs(z_lo_end - z_hi_end) > 0.02 * z_span:
            el_verts = [
                [ref[1] * k, ref[0] * k, ref[2]],
                [(ref[1] + rr_c * dyc) * k, (ref[0] + rr_c * dxc) * k, z_hi_end],
                [(ref[1] + rr_c * dyc) * k, (ref[0] + rr_c * dxc) * k, z_lo_end],
            ]
            ax3.add_collection3d(Poly3DCollection([el_verts], facecolors="#f59e0b", edgecolors="#d97706",
                                                  linewidths=0.5, ls="--", alpha=0.15))

    # In-situ 3-D volumetric dB polar lobe of the selected beam (scaled to 0.30 * h_span around array).
    r_lobe_h = 0.30 * h_span
    r_lobe_z = 0.36 * z_span
    Xl = ref[0] + FRAC_sphere * r_lobe_h * U_sphere[..., 0]
    Yl = ref[1] + FRAC_sphere * r_lobe_h * U_sphere[..., 1]
    Zl = np.clip(ref[2] + FRAC_sphere * r_lobe_z * U_sphere[..., 2], z_top - 0.08 * z_span, z_bot + 0.08 * z_span)
    fcols = cm.turbo(0.12 + 0.82 * FRAC_sphere)
    fcols[..., 3] = np.where(FRAC_sphere > 0.02, 0.74, 0.0)
    ax3.plot_surface(Yl * k, Xl * k, Zl, facecolors=fcols, rstride=1, cstride=1, linewidth=0.12,
                     edgecolor=(0.1, 0.25, 0.4, 0.15), antialiased=True, shade=False)

    if FRAC_proj is not None:
        Xp = proj[0] + FRAC_proj * (0.20 * h_span) * U_sphere[..., 0]
        Yp = proj[1] + FRAC_proj * (0.20 * h_span) * U_sphere[..., 0 * 0 + 1]
        Zp = np.clip(proj[2] + FRAC_proj * (0.24 * z_span) * U_sphere[..., 2], z_top - 0.05 * z_span, z_bot + 0.05 * z_span)
        pcols = cm.Oranges(0.3 + 0.65 * FRAC_proj)
        pcols[..., 3] = np.where(FRAC_proj > 0.05, 0.30, 0.0)
        ax3.plot_surface(Yp * k, Xp * k, Zp, facecolors=pcols, rstride=2, cstride=2, linewidth=0, shade=False)

    # Ownship track, targets, target trajectories/velocity vectors, and one-way sources.
    if motion.get("track") and len(motion["track"]) > 1:
        trk = np.asarray(motion["track"], float)
        ax3.plot(trk[:, 1] * k, trk[:, 0] * k, trk[:, 2], color=INK, lw=1.6, zorder=8)
    ax3.scatter([ref[1] * k], [ref[0] * k], [ref[2]], color=INK, marker="^", s=44, zorder=10)

    tgt_tracks = motion.get("targets") if motion.get("moving") else None
    seen_labels: set[str] = set()
    for ti, t in enumerate(targets):
        tp = np.asarray(t["position"], float)
        _plumb(tp, "#8f1d14")
        ax3.scatter([tp[1] * k], [tp[0] * k], [tp[2]], color="#c0392b", s=28, depthshade=False, zorder=9)
        ax3.plot([ref[1] * k, tp[1] * k], [ref[0] * k, tp[0] * k], [ref[2], tp[2]],
                 color="#c0392b", lw=0.85, alpha=0.55, ls="-.")
        if tgt_tracks and ti < len(tgt_tracks) and len(tgt_tracks[ti]) > 1:
            mtr = np.asarray(tgt_tracks[ti], float)
            if float(np.linalg.norm(mtr[-1] - mtr[0])) > 1e-3:
                ax3.plot(mtr[:, 1] * k, mtr[:, 0] * k, mtr[:, 2], color="#e67e22", lw=1.7, alpha=0.92, zorder=9)
                ax3.scatter([mtr[-1, 1] * k], [mtr[-1, 0] * k], [mtr[-1, 2]], color="#e67e22", marker=">",
                            s=24, depthshade=False, zorder=9)
        lbl = str(t.get("label") or "")
        if lbl and lbl not in seen_labels and len(seen_labels) < 4:
            seen_labels.add(lbl)
            ax3.text(tp[1] * k, tp[0] * k, tp[2], f" {lbl}", fontsize=7.5, color="#8f1d14")
    for o in oneway:
        op = np.asarray(o["position"], float)
        _plumb(op, "#6a1b9a")
        ax3.scatter([op[1] * k], [op[0] * k], [op[2]], color="#6a1b9a", marker="*", s=55, depthshade=False, zorder=9)
        ax3.plot([ref[1] * k, op[1] * k], [ref[0] * k, op[0] * k], [ref[2], op[2]],
                 color="#6a1b9a", lw=0.8, alpha=0.50, ls="-.")
        ax3.text(op[1] * k, op[0] * k, op[2], f" {o['label']}", fontsize=7.5, color="#6a1b9a")

    ax3.set_xlim(y0 * k, y1 * k)
    ax3.set_ylim(x0 * k, x1 * k)
    ax3.set_zlim(z_bot + 0.06 * z_span, z_top - 0.06 * z_span)
    ax3.set_box_aspect((1.0, 1.0, 0.56))
    look_az = float(np.degrees(np.arctan2(look_fwd[0], look_fwd[1])))
    ax3.view_init(elev=25.0, azim=look_az - 142.0)
    ax3.set_xlabel(f"East y ({unit})", fontsize=8, labelpad=2)
    ax3.set_ylabel(f"North x ({unit})", fontsize=8, labelpad=2)
    ax3.set_zlabel("Depth z (m)", fontsize=8, labelpad=2)
    ax3.tick_params(labelsize=7, pad=1)
    vex_eff = h_span / max(z_span, 1e-3) * 0.56
    vex_str = f", z x{vex_eff:.0f}" if vex_eff >= 2.0 else ""
    if n_formed > 1:
        ax3.set_title(
            f"3-D scene, {n_formed} formed RX beams ({float(b_cfg[0]):+.0f}..{float(b_cfg[1]):+.0f}°) & beam@{steer_deg:+.1f}°{vex_str}",
            fontsize=8.6, loc="left", pad=4,
        )
    else:
        ax3.set_title(f"3-D scene, multipath & RX beam (steered {steer_deg:+.1f} deg{vex_str})", fontsize=9, loc="left", pad=4)

    # --- Panel 2 (Top-Right): True-Angle 3-D Array Elements & Volumetric Lobe ---
    dh = hyd - ref
    dp = proj - ref
    arr_span = max(float(np.linalg.norm(dh, axis=1).max()) if len(hyd) > 1 else 0.0,
                   float(np.linalg.norm(dp)), 0.15) * 1.35
    rows_z = sorted({round(float(z), 2) for z in hyd[:, 2]})
    row_cols = [ROW_COLOURS[rows_z.index(round(float(p[2]), 2)) % len(ROW_COLOURS)] for p in hyd]
    ax_arr.scatter(dh[:, 1], dh[:, 0], dh[:, 2], c=row_cols, s=18 if len(hyd) <= 48 else 9, depthshade=False, zorder=8)
    ax_arr.scatter([dp[1]], [dp[0]], [dp[2]], color="#d9822b", marker="D", s=26, depthshade=False, zorder=9)

    r_true = 0.92 * arr_span
    Xt = FRAC_sphere * r_true * U_sphere[..., 0]
    Yt = FRAC_sphere * r_true * U_sphere[..., 1]
    Zt = FRAC_sphere * r_true * U_sphere[..., 2]
    fcols2 = cm.turbo(0.12 + 0.82 * FRAC_sphere)
    fcols2[..., 3] = np.where(FRAC_sphere > 0.02, 0.45, 0.0)
    ax_arr.plot_surface(Yt, Xt, Zt, facecolors=fcols2, rstride=2, cstride=2, linewidth=0.1,
                        edgecolor=(0.1, 0.25, 0.4, 0.12), shade=False)
    ax_arr.plot([0.0, look_fwd[1] * r_true], [0.0, look_fwd[0] * r_true], [0.0, look_fwd[2] * r_true],
                color="#1f5fae", lw=1.4)
    ax_arr.set_xlim(-arr_span, arr_span)
    ax_arr.set_ylim(-arr_span, arr_span)
    ax_arr.set_zlim(arr_span, -arr_span)
    ax_arr.set_box_aspect((1.0, 1.0, 0.82))
    ax_arr.view_init(elev=24.0, azim=look_az - 135.0)
    ax_arr.set_xlabel("dy (m)", fontsize=7.5, labelpad=1)
    ax_arr.set_ylabel("dx (m)", fontsize=7.5, labelpad=1)
    ax_arr.set_zlabel("dz (m)", fontsize=7.5, labelpad=1)
    ax_arr.tick_params(labelsize=6.5, pad=0)
    row_note = f", {len(rows_z)} rows" if len(rows_z) > 1 else ""
    ax_arr.set_title(f"Array ({len(hyd)} ch{row_note}, ap {beams.get('aperture_m', 0.0):.2f} m) & true-angle 3-D lobe",
                     fontsize=8.5, loc="left", pad=2)

    # --- Panel 3 (Bottom-Right): 2-D Azimuth x Elevation Beam Pattern (dB) ---
    im = ax_map.imshow(DB_loc, extent=[az_loc[0], az_loc[-1], el_loc[-1], el_loc[0]],
                       aspect="auto", cmap="turbo", vmin=-35.0, vmax=0.0, interpolation="bilinear")
    if np.min(DB_loc) < -3.0 < np.max(DB_loc):
        ax_map.contour(az_loc, el_loc, DB_loc, levels=[-3.0], colors=["#ffffff"], linewidths=1.2)
    if DB_proj_loc is not None and np.min(DB_proj_loc) < -3.0 < np.max(DB_proj_loc):
        ax_map.contour(az_loc, el_loc, DB_proj_loc, levels=[-3.0], colors=["#ffb347"], linewidths=1.0, linestyles="--")
    cb = fig.colorbar(im, ax=ax_map, pad=0.02, fraction=0.05)
    cb.set_label("dB", fontsize=7.5, labelpad=2)
    cb.ax.tick_params(labelsize=6.5)
    ax_map.set_xlabel("azimuth from look (deg)", fontsize=8)
    ax_map.set_ylabel("elevation, down + (deg)", fontsize=8)
    ax_map.tick_params(labelsize=7)
    ax_map.set_title(rx_3db_label(bw_az_3db, bw_el_3db, _is_line(hyd), (beams.get("chain") or {}).get("window"),
                                  sonar_d["center_frequency"]), fontsize=8.5, loc="left")

    b_lo, b_hi = sonar_d["band_hz"]
    fig.suptitle(
        f"{name} — {sonar_d['name']} ({sonar_d['mode']}, {len(hyd)} ch, {b_lo / 1e3:.4g}-{b_hi / 1e3:.4g} kHz) · "
        f"tier {trace['tier']} · 3-D beam & scene view",
        fontsize=10, color=INK, y=0.965,
    )
    n_bytes = _save_quantized(fig, out_path)
    plt.close(fig)
    return {"scenario": name, "bytes": n_bytes, "steer_deg": round(steer_deg, 2),
            "bw_az_deg": None if bw_az_3db is None else round(bw_az_3db, 2),
            "bw_el_deg": None if bw_el_3db is None else round(bw_el_3db, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", default="", help="comma-separated scenario names (default: every scenario)")
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures" / "scenes"))
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [n for n in args.only.split(",") if n] or sorted(list_configs("scenarios"))
    for name in names:
        out_path = out_dir / f"{name}_3d.png"
        info = render_scenario_3d(name, str(out_path))
        print(f"[{name}] {out_path.name} ({info['bytes'] // 1024} kB) steer={info['steer_deg']} az={info['bw_az_deg']} el={info['bw_el_deg']}",
              flush=True)


if __name__ == "__main__":
    main()
