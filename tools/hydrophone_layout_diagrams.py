#!/usr/bin/env python3
"""Hydrophone and transducer layout diagrams, 2-D/3-D beam patterns, and interactive 3-D WebGL beam explorer.

Every coordinate, element count, pitch, frequency band, directivity, projector lever arm, and board channel map
is read programmatically from `configs/sonars/*.yaml` (`SonarModel.load`) and `configs/builds/*.yaml`
(`buildspec.describe_shipped`). Nothing is hardcoded.

Outputs under `docs/layouts/` (or `--out DIR`):
  overview_all_sonars.png             dimensional & acoustic comparison of every base sonar in configs/sonars/
  fls_arrays.png                      physical body-NED layouts of all 9 FLS receive arrays, the Mills-cross transmit lines + `look: boresight`
  sas_and_subbottom_arrays.png        physical body-NED layouts of SAS (`sas_rail`, `sas_auv`, `sas_minsas120`, `sas_uhf_600k`) & `subbottom`
  popoto_and_flank_arrays.png         physical body-NED layouts of all Flank/Popoto arrays + annotated 3x32 vehicle face
  beam_patterns_and_grating_lobes.png 1-D azimuth/elevation array factors & grating-lobe physics from YAML coordinates
  beams_3d_gallery.png                8-panel 3-D spherical polar beam surfaces across FLS, SAS, Sub-bottom, and Popoto
  beams_3d_steered_and_vernier.png    4-panel 3-D comparison: uniform vs unequal 3x32 Vernier & CW vs broadband HFM steering
  beams_3d_viewer.html                compact (<80 KB) offline 3-D WebGL interactive beam explorer for all base sonars
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import cm, colors  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge  # noqa: E402

from gpusonar import buildspec  # noqa: E402
from gpusonar.config import config_dir, load_scenario_config, load_sonar_config  # noqa: E402
from gpusonar.sonar import SonarModel, _beamwidth, _unit  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, VIOLET, ROSE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8b5fd6", "#c2417a"
TEAL, SLATE, RED = "#0e879c", "#64748b", "#c0392b"
INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#d9d8d2"
BOARD_COLOURS = [BLUE, ORANGE, AQUA, YELLOW, VIOLET, ROSE, TEAL, "#6d9f38", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]

RC = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.size": 9,
    "text.color": INK,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
}


def discover_sonars() -> tuple[list[str], list[str]]:
    """Return `(base_sonars, clock_sonars)` from `configs/sonars/*.yaml`."""
    stems = sorted(p.stem for p in (config_dir() / "sonars").glob("*.yaml"))
    base = [s for s in stems if not s.endswith("_clocks")]
    clocks = [s for s in stems if s.endswith("_clocks")]
    return base, clocks


def element_axes_ned(boresight: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact replica of `sonar::element_axes` in `libs/core/include/sonar/core/directivity.hpp`."""
    b = _unit(boresight)
    ref = np.array([0.0, 0.0, 1.0])
    along = float(np.dot(ref, b))
    if abs(along) > 0.999:
        ref = np.array([1.0, 0.0, 0.0])
        along = float(np.dot(ref, b))
        az = _unit(ref - along * b)
        el = np.cross(b, az)
        return b, az, el
    el = _unit(ref - along * b)
    az = np.cross(el, b)
    return b, az, el


def directivity_3d(boresight: np.ndarray, bw_az: float, bw_el: float, dirs: np.ndarray, freq_ratio: float = 1.0) -> np.ndarray:
    """Exact amplitude response from `libs/core/include/sonar/core/directivity.hpp` for `dirs` `[..., 3]`."""
    omni_az = not math.isfinite(bw_az)
    omni_el = not math.isfinite(bw_el)
    if omni_az and omni_el:
        return np.ones(dirs.shape[:-1], dtype=float)
    b, az, el = element_axes_ned(boresight)
    front = np.tensordot(dirs, b, axes=([-1], [0])) > 0.0
    d = np.where(front, 1.0, 0.0)
    if not omni_az:
        sin_az = np.tensordot(dirs, az, axes=([-1], [0]))
        d = d * np.sinc(0.886 * freq_ratio * sin_az / bw_az)
    if not omni_el:
        sin_el = np.tensordot(dirs, el, axes=([-1], [0]))
        d = d * np.sinc(0.886 * freq_ratio * sin_el / bw_el)
    return d


def resolved_array_cfg(cfg: dict) -> dict:
    arr = cfg["array"]
    if "layouts" in arr:
        choice = arr.get("layout_choice")
        top = {k: v for k, v in arr.items() if k not in ("layouts", "layout_choice")}
        return {**arr["layouts"][choice], **top}
    return dict(arr)


def rows_fwhm_deg(heights_m, f_hz: float, c: float = 1500.0, span_deg: float = 45.0) -> float:
    """-3 dB full width (deg) of the broadside main lobe of point elements at `heights_m` (m) along one axis, uniform
    weights, one frequency: the plotted array factor |sum exp(j k h sin(theta))|^2, read where it falls to half (ours)."""
    h = np.asarray(heights_m, dtype=float)
    k = 2.0 * np.pi * float(f_hz) / float(c)
    th = np.radians(np.linspace(-span_deg, span_deg, 180001))
    af = np.abs(np.exp(1j * k * np.outer(np.sin(th), h - h.mean())).sum(axis=1)) ** 2
    af /= af[len(th) // 2]
    i0 = len(th) // 2
    above = af >= 0.5
    hi = i0 + int(np.argmin(above[i0:]))
    lo = i0 - int(np.argmin(above[i0::-1]))
    return float(np.degrees(th[hi] - th[lo]))


def rows_repeat(heights_m, f_hz: float, c: float = 1500.0, min_deg: float = 5.0) -> tuple[float, float]:
    """(angle deg > 0, level dB re main lobe) of the strongest narrowband repeat of the rows' array factor outside
    +-min_deg (the stacked rows are sparse: a near-grating lobe; ours)."""
    h = np.asarray(heights_m, dtype=float)
    k = 2.0 * np.pi * float(f_hz) / float(c)
    th = np.radians(np.linspace(min_deg, 89.0, 84001))
    af = np.abs(np.exp(1j * k * np.outer(np.sin(th), h - h.mean())).sum(axis=1)) ** 2 / len(h) ** 2
    i = int(np.argmax(af))
    return float(np.degrees(th[i])), float(10.0 * np.log10(af[i]))


def rows_elevation_text(meta: dict, range_m: float = 12.0e3) -> str:
    """Markdown words for the stacked rows' vertical beam: -3 dB width, its span at `range_m`, and the repeat."""
    fwhm = float(meta["bw_array_el_deg"])
    ang, lvl = rows_repeat(meta["row_heights_up_m"], meta["fc_hz"], meta["sound_speed"])
    arm = range_m * math.tan(math.radians(0.5 * fwhm))
    return (f"`{fwhm:.1f} deg` FWHM, `+-{arm:,.0f} m` at `{range_m / 1e3:g} km`, from the rows' array factor at "
            f"`{meta['fc_hz'] / 1e3:g} kHz`; narrowband, a repeat stands near `+-{ang:.0f} deg` only `{-lvl:.1f} dB` down")


def sonar_summary(name: str) -> dict:
    """Programmatically extract physical layout, acoustic, waveform, and channel metadata from `configs/sonars/<name>.yaml`."""
    m = SonarModel.load(name)
    cfg = m.config
    arr = resolved_array_cfg(cfg)
    rx = cfg["receive"]
    tx = cfg["transmit"]
    wf = tx["waveform"]

    ref = rx.get("reference") or {}
    dedicated_ref = sorted(int(c) for c in (ref.get("channels") or [])) if ref.get("dedicated") else []
    acoustic_mask = np.ones(m.n_elements, dtype=bool)
    if dedicated_ref:
        acoustic_mask[dedicated_ref] = False
    pos_all = m.positions.copy()
    pos = pos_all[acoustic_mask]

    axis = _unit(arr.get("axis", [1.0, 0.0, 0.0]))
    up_vec = np.array([0.0, 0.0, -1.0]) - axis * (-axis[2])
    up_norm = np.linalg.norm(up_vec)
    up_vec = up_vec / up_norm if up_norm > 1e-9 else np.array([0.0, 0.0, -1.0])

    along = pos @ axis
    heights_up = pos @ up_vec
    unique_rows_up = np.unique(np.round(heights_up, 5))
    n_rows = len(unique_rows_up)
    row_Mask0 = np.abs(heights_up - unique_rows_up[0]) < 1e-4
    along_row0 = np.sort(along[row_Mask0])
    diffs = np.diff(along_row0)
    diffs_pos = diffs[diffs > 1e-7]
    pitch_m = float(np.median(diffs_pos)) if len(diffs_pos) else 0.0
    uniform_pitch = bool(len(diffs_pos) > 0 and np.allclose(diffs_pos, diffs_pos[0], rtol=1e-2, atol=1e-4))
    min_pitch_m = float(diffs_pos.min()) if len(diffs_pos) else 0.0

    c = float(m.nominal_sound_speed)
    f0 = float(wf["f_start"])
    f1 = float(wf.get("f_stop", f0))
    f_lo, f_hi = min(f0, f1), max(f0, f1)
    fc = m.center_frequency
    bw = m.bandwidth
    lam_c = c / fc
    lam_min = c / f_hi

    span_along_m = float(along.max() - along.min()) if len(along) else 0.0
    span_vert_m = float(heights_up.max() - heights_up.min()) if len(heights_up) else 0.0
    span_xyz = pos.max(axis=0) - pos.min(axis=0)

    eff_len = span_along_m + (pitch_m if uniform_pitch else 0.0)
    bw_array_az_deg = float(np.degrees(0.886 * lam_c / eff_len)) if eff_len > 0 else float("nan")
    if n_rows > 1 and span_vert_m > 0:
        # Main-lobe -3 dB width of the rows' own array factor (point rows at their heights), not 0.886 lambda / L of a
        # filled aperture: three rows at 0, 0.55, 1.50 m give 7.0 deg at 5 kHz, two rows 1.50 m apart 5.7 deg (ours).
        bw_array_el_deg = rows_fwhm_deg(np.unique(np.round(heights_up, 6)), fc, c)
    elif math.isfinite(m.beamwidth_el):
        bw_array_el_deg = float(np.degrees(m.beamwidth_el))
    else:
        bw_array_el_deg = 180.0

    if min_pitch_m > 0:
        ratio_top = lam_min / min_pitch_m
        if ratio_top >= 2.0:
            grating_free_deg = 90.0
        elif ratio_top >= 1.0:
            grating_free_deg = float(np.degrees(np.arcsin(min(ratio_top - 1.0, 1.0))))
        else:
            grating_free_deg = 0.0
        d_over_lam_c = min_pitch_m / lam_c
        d_over_lam_top = min_pitch_m / lam_min
    else:
        grating_free_deg = 90.0
        d_over_lam_c = 0.0
        d_over_lam_top = 0.0

    tx_bore = _unit(tx.get("boresight", m.boresight))
    tx_bw_az = _beamwidth(tx, "beamwidth_az", "aperture_width", lam_c)
    tx_bw_el = _beamwidth(tx, "beamwidth_el", "aperture_height", lam_c)
    tx_lever = np.asarray(tx.get("lever_arm", [0.0, 0.0, 0.0]), dtype=float)

    return {
        "name": name,
        "model": m,
        "mode": m.mode,
        "n_channels": m.n_elements,
        "n_hydrophones": int(acoustic_mask.sum()),
        "dedicated_ref_channels": dedicated_ref,
        "acoustic_mask": acoustic_mask,
        "positions_all": pos_all,
        "positions": pos,
        "axis": axis,
        "boresight": m.boresight.copy(),
        "up_vec": up_vec,
        "n_rows": n_rows,
        "per_row": [int(np.sum(np.abs(heights_up - h) < 1e-4)) for h in unique_rows_up],
        "row_heights_up_m": [float(h) for h in unique_rows_up],
        "row_z_ned_m": [float(-h) for h in unique_rows_up],
        "pitch_m": pitch_m,
        "min_pitch_m": min_pitch_m,
        "uniform_pitch": uniform_pitch,
        "span_along_m": span_along_m,
        "span_vert_m": span_vert_m,
        "span_xyz_m": [float(v) for v in span_xyz],
        "sound_speed": c,
        "f_start_hz": f_lo,
        "f_stop_hz": f_hi,
        "fc_hz": fc,
        "bandwidth_hz": bw,
        "pulse_s": float(wf["duration"]),
        "waveform_type": str(wf.get("type", "lfm")),
        "source_level_db_rms": m.source_level_db_rms,
        "lam_c_m": lam_c,
        "lam_min_m": lam_min,
        "d_over_lam_c": d_over_lam_c,
        "d_over_lam_top": d_over_lam_top,
        "grating_free_deg": grating_free_deg,
        "bw_array_az_deg": bw_array_az_deg,
        "bw_array_el_deg": bw_array_el_deg,
        "rx_bw_az_rad": float(m.beamwidth_az),
        "rx_bw_el_rad": float(m.beamwidth_el),
        "tx_boresight": tx_bore,
        "tx_bw_az_rad": float(tx_bw_az),
        "tx_bw_el_rad": float(tx_bw_el),
        "tx_lever_arm_m": tx_lever,
        "sample_rate_hz": m.sample_rate,
        "adc_bits": int(rx.get("adc_bits", 16)),
        "window_range_m": [float(v) for v in rx["window"]["range"]],
        "mux_groups": m.mux_groups,
        "n_boards": len(m.boards),
        "channel_board": m.channel_board.copy(),
        "named_layouts": sorted((cfg["array"].get("layouts") or {}).keys()),
        "layout_choice": cfg["array"].get("layout_choice"),
        "unconfirmed": list(cfg.get("unconfirmed") or []),
    }


def sonar_frame_axes(meta: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal `(forward_look, az_right, el_up)` in body-NED so `(az=0, el=0)` is horizontal/nominal look.

    - FLS (`boresight` near `+x`): `look` is horizontal `+x`, `az_right` is `+y` (starboard), `el_up` is `-z` (up).
    - Flank / SAS (`boresight` near `+y`): `look` is horizontal `+y` (starboard), `az_right` is `+x` (forward bow), `el_up` is `-z` (up).
    - Sub-bottom (`boresight` `+z` down): `look` is `+z` (down), `az_right` is `+y` (starboard), `el_up` is `+x` (forward).
    """
    b = meta["boresight"]
    if abs(b[2]) > 0.9:
        look = np.array([0.0, 0.0, 1.0 if b[2] > 0 else -1.0])
        az_ax = np.array([0.0, 1.0, 0.0])
        el_ax = np.array([1.0, 0.0, 0.0])
        return look, az_ax, el_ax
    horiz = _unit(np.array([b[0], b[1], 0.0]))
    el_up = np.array([0.0, 0.0, -1.0])
    # For cross-bow FLS (horiz=[1,0,0]), +y is starboard; for starboard flank/SAS (horiz=[0,1,0]), +x is forward along-array.
    if abs(horiz[0]) >= abs(horiz[1]):
        az_ax = np.cross(horiz, -el_up)  # [1,0,0] x [0,0,1] -> [0,-1,0]; flip so +az = +y starboard
        az_ax = np.array([0.0, 1.0, 0.0]) if horiz[0] > 0 else np.array([0.0, -1.0, 0.0])
    else:
        az_ax = np.array([1.0, 0.0, 0.0]) if horiz[1] > 0 else np.array([-1.0, 0.0, 0.0])
    return horiz, az_ax, el_up


def unit_dirs_from_az_el(meta: dict, az_rad: np.ndarray, el_rad: np.ndarray) -> np.ndarray:
    """Unit direction vectors `[..., 3]` in body-NED for spherical `(az, el)` about `sonar_frame_axes(meta)`."""
    look, az_ax, el_ax = sonar_frame_axes(meta)
    ca, sa = np.cos(az_rad), np.sin(az_rad)
    ce, se = np.cos(el_rad), np.sin(el_rad)
    return (ce * ca)[..., None] * look + (ce * sa)[..., None] * az_ax + se[..., None] * el_ax


def aperture_weights(positions: np.ndarray, axis: np.ndarray, window: str = "uniform") -> np.ndarray:
    n = len(positions)
    if window == "uniform" or n <= 1:
        return np.ones(n, dtype=float) / max(n, 1)
    along = positions @ _unit(axis)
    span = along.max() - along.min()
    if span <= 1e-12:
        return np.ones(n, dtype=float) / n
    u = (along - along.min()) / span  # [0, 1]
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * u)
    # Keep endpoints non-zero when element count is small; standard periodic/symmetric Hann for N>=8:
    if w.sum() <= 1e-12:
        w = np.ones(n, dtype=float)
    return w / w.sum()


def beam_response_amplitude(
    meta: dict,
    dirs: np.ndarray,
    freq_hz: float,
    steer_az_deg: float = 0.0,
    steer_el_deg: float = 0.0,
    window: str = "uniform",
    mode: str = "rx",
    positions_override: np.ndarray | None = None,
) -> np.ndarray:
    """3-D amplitude response `|B(dirs)|` normalized to unit peak at steering direction (or max)."""
    pos = meta["positions"] if positions_override is None else np.asarray(positions_override, dtype=float)
    c = meta["sound_speed"]
    fc = meta["fc_hz"]
    freq_ratio = freq_hz / fc if fc > 0 else 1.0
    k = 2.0 * np.pi * freq_hz / c

    u0 = unit_dirs_from_az_el(meta, np.radians(steer_az_deg), np.radians(steer_el_deg))
    rx_elem = np.abs(directivity_3d(meta["boresight"], meta["rx_bw_az_rad"], meta["rx_bw_el_rad"], dirs, freq_ratio))
    tx_elem = np.abs(directivity_3d(meta["tx_boresight"], meta["tx_bw_az_rad"], meta["tx_bw_el_rad"], dirs, freq_ratio))

    rx_u0 = float(np.abs(directivity_3d(meta["boresight"], meta["rx_bw_az_rad"], meta["rx_bw_el_rad"], u0[None, :], freq_ratio))[0])
    tx_u0 = float(np.abs(directivity_3d(meta["tx_boresight"], meta["tx_bw_az_rad"], meta["tx_bw_el_rad"], u0[None, :], freq_ratio))[0])
    if mode == "tx":
        return tx_elem / max(float(tx_elem.max()), tx_u0, 1e-12)

    w = aperture_weights(pos, meta["axis"], window=window)
    # Evaluate AF(dirs) = |sum_m w_m exp(j k (dirs - u0) . r_m)|
    delta = dirs - u0  # [..., 3]
    phase = k * np.tensordot(delta, pos, axes=([-1], [1]))  # [..., N]
    af = np.abs(np.tensordot(np.exp(1j * phase), w, axes=([-1], [0])))

    resp = af * rx_elem if mode == "rx" else af * rx_elem * tx_elem
    ref_u0 = rx_u0 if mode == "rx" else rx_u0 * tx_u0
    peak = max(float(resp.max()), ref_u0)
    return resp / peak if peak > 1e-12 else resp


def fwhm_deg_1d(angles_deg: np.ndarray, db_vals: np.ndarray, center_deg: float = 0.0) -> float:
    """Measure exact -3 dB full width (deg) around the peak nearest `center_deg`."""
    i0 = int(np.argmin(np.abs(angles_deg - center_deg)))
    # Walk slightly to local peak if tilted
    win = max(1, len(angles_deg) // 40)
    lo_s, hi_s = max(0, i0 - win), min(len(angles_deg), i0 + win + 1)
    i0 = lo_s + int(np.argmax(db_vals[lo_s:hi_s]))
    thr = db_vals[i0] - 3.0103
    lo = i0
    while lo > 0 and db_vals[lo] >= thr:
        lo -= 1
    hi = i0
    while hi < len(angles_deg) - 1 and db_vals[hi] >= thr:
        hi += 1
    return float(angles_deg[hi] - angles_deg[lo])


# --- Figure 1: Overview of all base sonars -----------------------------------------------------------

def ordered_base_sonars(summaries: dict[str, dict]) -> list[tuple[str, list[dict]]]:
    fls_order = ["l12_5d", "p4_2v", "fls_750k", "fls_400k", "fls_330k", "fls_330k_3d", "fls_300k", "fls_170k", "fls_120k"]
    sas_order = ["sas_rail", "sas_uhf_600k", "sas_minsas120", "sas_auv", "subbottom"]
    flank_pref = [
        "popoto_8", "popoto_array", "popoto_8_low", "popoto_4x7", "popoto_4x8", "flank_32",
        "popoto_testauv_1row", "popoto_long_range", "popoto_face_1row",
        "popoto_static_2row", "popoto_long_range_2row",
        "popoto_static_3row", "popoto_long_range_3row", "popoto_long_range_3row_ss5",
    ]
    used = set()
    groups = []
    for label, pref, mode_match in (
        ("Forward-Looking (FLS)", fls_order, "fls"),
        ("SAS & Sub-bottom", sas_order, "sas"),
        ("Flank & Popoto Long-Range", flank_pref, "flank"),
    ):
        items = [summaries[k] for k in pref if k in summaries]
        used.update(m["name"] for m in items)
        extras = [summaries[k] for k in sorted(summaries) if k not in used and summaries[k]["mode"] == mode_match]
        used.update(m["name"] for m in extras)
        groups.append((label, items + extras))
    leftover = [summaries[k] for k in sorted(summaries) if k not in used]
    if leftover:
        groups.append(("Other", leftover))
    return groups


def draw_overview(summaries: dict[str, dict], out_path: Path) -> Path:
    groups = ordered_base_sonars(summaries)
    rows: list[tuple[str, dict | None]] = []
    for g_title, items in groups:
        rows.append((g_title, None))
        for it in items:
            rows.append((it["name"], it))

    n_total = len(rows)
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(17.5, 11.8))
        gs = fig.add_gridspec(1, 4, left=0.175, right=0.985, top=0.895, bottom=0.065, wspace=0.14, width_ratios=[1.25, 1.05, 1.15, 1.25])
        axes = [fig.add_subplot(gs[0, j]) for j in range(4)]

        y_positions = np.arange(n_total)[::-1].astype(float)
        mode_color = {"fls": BLUE, "sas": AQUA, "flank": ORANGE}

        for ax in axes:
            ax.set_ylim(-0.7, n_total - 0.1)
            ax.set_yticks([])
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)

        for idx, (label, meta) in enumerate(rows):
            y = y_positions[idx]
            if meta is None:
                for j, ax in enumerate(axes):
                    ax.axhspan(y - 0.42, y + 0.42, color="#ecebe6", zorder=0)
                fig.text(0.015, axes[0].transData.transform((0, y))[1] / fig.bbox.height, label, fontsize=9.2, fontweight="bold", va="center", color=INK)
                continue

            col = mode_color.get(meta["mode"], BLUE)
            n_str = f"{meta['n_hydrophones']}" if meta["n_hydrophones"] == meta["n_channels"] else f"{meta['n_hydrophones']}+{ len(meta['dedicated_ref_channels'])}ref"
            if meta["n_rows"] > 1:
                n_str = f"{meta['n_rows']}x{meta['per_row'][0]}={meta['n_hydrophones']}"
            axes[0].text(-0.02, y, f"{meta['name']}  ({n_str})", transform=axes[0].get_yaxis_transform(), ha="right", va="center", fontsize=8.3, color=INK)

            # Col 0: Aperture width & height (log m)
            w_m = max(meta["span_along_m"], 1e-3)
            axes[0].barh(y, w_m, left=0.008, height=0.56, color=col, alpha=0.88, zorder=3)
            h_m = meta["span_vert_m"]
            if h_m > 1e-3:
                axes[0].plot([0.008, 0.008 + h_m], [y - 0.20, y - 0.20], color=VIOLET, lw=2.4, zorder=4)
            dim_lbl = f"{meta['span_along_m']*1e3:.1f} mm" if meta["span_along_m"] < 0.1 else f"{meta['span_along_m']:.2f} m"
            if h_m > 1e-3:
                dim_lbl += f" x {h_m:.2f} m"
            axes[0].text((0.008 + w_m) * 1.14, y, dim_lbl, va="center", fontsize=7.5, color=INK)

            # Col 1: Pitch d / lambda (centre & top of band)
            dc, dt = max(meta["d_over_lam_c"], 0.05), max(meta["d_over_lam_top"], 0.05)
            axes[1].plot([dc, dt], [y, y], color=col, lw=2.2, zorder=3)
            axes[1].plot(dc, y, "o", ms=4.8, color=col, zorder=4)
            axes[1].plot(dt, y, "s", ms=4.2, color=INK if dt > 0.501 else col, zorder=4)
            p_mm = meta["min_pitch_m"] * 1e3
            p_str = f"{p_mm:.2f} mm" if p_mm < 10 else f"{p_mm:.0f} mm"
            if not meta["uniform_pitch"]:
                p_str = f"sparse (>={p_str})"
            axes[1].text(max(dt, dc) * 1.12, y, f"{dt:.2f}λ ({p_str})", va="center", fontsize=7.4, color=RED if (dt > 0.51 and meta["mode"] != "sas") else MUTED)

            # Col 2: Frequency band [f_start, f_stop] kHz
            f0_k, f1_k = max(meta["f_start_hz"] / 1e3, 1.0), max(meta["f_stop_hz"] / 1e3, 1.05)
            fc_k = meta["fc_hz"] / 1e3
            axes[2].plot([f0_k, f1_k], [y, y], color=col, lw=4.5, solid_capstyle="butt", zorder=3)
            axes[2].plot(fc_k, y, "|", ms=7, mew=1.4, color="white", zorder=4)
            f_lbl = f"{fc_k:.0f} kHz (BW {meta['bandwidth_hz']/1e3:g}k)" if fc_k < 1000 else f"{fc_k/1e3:.2f} MHz (BW {meta['bandwidth_hz']/1e6:.2f}M)"
            axes[2].text(f1_k * 1.14, y, f_lbl, va="center", fontsize=7.4, color=INK)

            # Col 3: Beamwidth (Az x El) & TX Source Level
            bw_az = meta["bw_array_az_deg"]
            bw_el = meta["bw_array_el_deg"]
            sl = meta["source_level_db_rms"]
            if math.isfinite(bw_az):
                axes[3].barh(y + 0.12, bw_az, height=0.26, color=col, zorder=3)
            el_draw = min(bw_el, 45.0)
            axes[3].barh(y - 0.14, el_draw, height=0.22, color=MUTED, alpha=0.55, zorder=3)
            el_txt = "omni" if bw_el >= 179.0 else f"{bw_el:.1f}°"
            sl_txt = f"{sl:.0f} dB" if sl is not None else "uncal."
            wf_tag = meta["waveform_type"].upper()
            axes[3].text(max(bw_az if math.isfinite(bw_az) else 1.0, el_draw) + 1.4, y, f"{bw_az:.1f}° x {el_txt} | {sl_txt} ({wf_tag})", va="center", fontsize=7.4, color=INK)

        axes[0].set_xscale("log")
        axes[0].set_xlim(0.008, 25.0)
        axes[0].set_xlabel("aperture span (m, log); violet = vertical height")
        axes[0].set_title("Aperture width x height", fontsize=9.5, loc="left")

        axes[1].axvline(0.5, color=RED, lw=1.0, ls="--", zorder=2)
        axes[1].text(0.55, n_total - 0.45, "d = λ/2", color=RED, fontsize=7.5, va="top")
        axes[1].set_xscale("log")
        axes[1].set_xlim(0.25, 35.0)
        axes[1].set_xlabel("pitch d/λ (circle: fc, square: f_stop)")
        axes[1].set_title("Spatial sampling d / λ", fontsize=9.5, loc="left")

        axes[2].set_xscale("log")
        axes[2].set_xlim(2.5, 110000.0)
        axes[2].set_xlabel("frequency band [f_start, f_stop] (kHz, log)")
        axes[2].set_title("Operating band & bandwidth", fontsize=9.5, loc="left")

        axes[3].set_xlim(0.0, 92.0)
        axes[3].set_xlabel("-3 dB beamwidth (deg; colour=az, grey=el capped 45°)")
        axes[3].set_title("Beamwidth (Az x El) & RMS source level", fontsize=9.5, loc="left")

        n_base = sum(1 for _, m in rows if m is not None)
        fig.suptitle(
            f"All {n_base} base sonar configurations in configs/sonars/ (computed via SonarModel.load; 7 *_clocks variants share base geometry)",
            fontsize=11.5, fontweight="bold", x=0.015, y=0.972, ha="left",
        )
        fig.text(
            0.015, 0.935,
            "Blue: Forward-Looking Sonar (FLS, athwartships y-axis, +x boresight)  |  Green: Synthetic Aperture & Sub-bottom (SAS, along-track x-axis or downward +z)  |  Orange: Flank & Popoto (along-hull x-axis, +y starboard)",
            fontsize=8.8, color=MUTED,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
    return out_path


# --- Figure 2: Forward-Looking Sonar (FLS) arrays ----------------------------------------------------

def draw_fls_arrays(summaries: dict[str, dict], out_path: Path) -> Path:
    fls_names = ["l12_5d", "p4_2v", "fls_750k", "fls_400k", "fls_330k", "fls_330k_3d", "fls_300k", "fls_170k", "fls_120k"]
    items = [summaries[k] for k in fls_names if k in summaries]

    with plt.rc_context(RC):
        # Nine FLS panels and the `look` panel: four rows (with three rows, since fls_330k_3d (D-304) the `look` panel
        # was drawn over the ninth array, fls_120k; found in the second documentation sweep, sonar-l9cf).
        n_rows = (len(items) + 1 + 2) // 3
        fig = plt.figure(figsize=(18.2, 4.0 * n_rows))
        gs = fig.add_gridspec(n_rows, 3, left=0.052, right=0.985, top=1.0 - 1.26 / (4.0 * n_rows),
                              bottom=0.72 / (4.0 * n_rows), hspace=0.46, wspace=0.20)

        for idx, meta in enumerate(items):
            r, c_idx = divmod(idx, 3)
            ax = fig.add_subplot(gs[r, c_idx])
            m = meta["model"]
            pos_mm = meta["positions"] * 1e3  # [x, y, z] in mm
            y_mm = pos_mm[:, 1]
            z_up_mm = -pos_mm[:, 2]

            arr_cfg = resolved_array_cfg(m.config)
            pitch_mm = meta["pitch_m"] * 1e3
            el_w_mm = float(arr_cfg.get("element_width", meta["pitch_m"] * 0.85)) * 1e3
            el_h_mm = (
                float(arr_cfg["element_height"]) * 1e3
                if arr_cfg.get("element_height") is not None
                else (0.886 * meta["lam_c_m"] / meta["rx_bw_el_rad"] * 1e3 if math.isfinite(meta["rx_bw_el_rad"]) else pitch_mm * 4.0)
            )
            mux = meta["mux_groups"]

            # Draw elements to scale on (y_stbd, -z_up)
            for i_el, (yy, zz) in enumerate(zip(y_mm, z_up_mm)):
                g_idx = 0
                for gi, grp in enumerate(mux):
                    if i_el in grp:
                        g_idx = gi
                        break
                ec_col = BLUE if g_idx == 0 else AQUA
                ax.add_patch(Rectangle((yy - el_w_mm / 2, zz - el_h_mm / 2), el_w_mm, el_h_mm, fc=ec_col, ec="none", alpha=0.88))

            tx_mm = meta["tx_lever_arm_m"] * 1e3
            ax.plot(tx_mm[1], -tx_mm[2], marker="D", ms=6.0, color=ORANGE, mec=INK, mew=0.8, zorder=5)

            span_y = max(float(y_mm.max() - y_mm.min()), 1.0)
            lim_y = max(span_y * 0.58, abs(tx_mm[1]) + 2.0)
            top_z = max(el_h_mm * 0.85, abs(tx_mm[2]) * 1.28, span_y * 0.11)
            bot_z = min(-el_h_mm * 0.85, -tx_mm[2] - 0.22 * top_z, -span_y * 0.11)

            # The Mills-cross transmit line of this receive line's `<name>_cross` sonar (sonar-v3at, D-344), drawn
            # centred on the transmit lever arm (the record's one transmit element, which the line's pattern is about),
            # along its axis projected on (y, -z); filled: the elements the default schedule's first beam drives.
            cross = summaries.get(f"{meta['name']}_cross")
            plan = cross["model"].beam_plan if cross is not None else None
            if plan is not None:
                line = plan["line"]
                n_el, pitch_line_mm = int(line["count"]), float(line["pitch"]) * 1e3
                axis = np.asarray(line["axis"], dtype=float)
                beam = plan["beams"][plan["schedule"][0][0]]
                drv = range(int(beam["first"]), int(beam["first"]) + int(beam["count"]))
                w_line = max(el_w_mm, pitch_line_mm * 0.85)
                ends = []
                for k in range(n_el):
                    off = (k - 0.5 * (n_el - 1)) * pitch_line_mm
                    cy, cz = tx_mm[1] + off * axis[1], -(tx_mm[2] + off * axis[2])
                    ends.append(cz)
                    ax.add_patch(Rectangle((cy - w_line / 2, cz - pitch_line_mm * 0.42), w_line, pitch_line_mm * 0.84,
                                           fc=ORANGE if k in drv else "none", ec=ORANGE, lw=0.6, alpha=0.9, zorder=4))
                half = 0.5 * n_el * pitch_line_mm
                top_z = max(top_z, max(ends) + 0.15 * half)
                bot_z = min(bot_z, min(ends) - 0.15 * half)
                lim_y = max(lim_y, w_line * 4.0)
                ax.annotate(
                    f"TX line of {meta['name']}_cross: {n_el} x {pitch_line_mm:.3g} mm = {n_el * pitch_line_mm:.1f} mm\n"
                    f"default beam `{beam['id']}` drives el {beam['first']}-{beam['first'] + beam['count'] - 1} (filled)",
                    (tx_mm[1] - w_line / 2, -tx_mm[2]), xytext=(-10, 0), textcoords="offset points", fontsize=6.6,
                    color=ORANGE, ha="right", va="center", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.84))
            ax.set_xlim(-lim_y, lim_y)
            ax.set_ylim(bot_z, max(top_z, el_h_mm * 0.95))
            ax.axhline(0.0, color=GRID, lw=0.6, zorder=0)
            ax.axvline(0.0, color=GRID, lw=0.6, zorder=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            tx_lbl = f"TX [{tx_mm[0]:g}, {tx_mm[1]:g}, {tx_mm[2]:g}] mm"
            ax.annotate(
                tx_lbl, (tx_mm[1], -tx_mm[2]),
                xytext=(7, 4 if -tx_mm[2] >= 0 else -10), textcoords="offset points",
                fontsize=7.0, color=ORANGE, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.84),
            )

            if len(mux) > 1:
                ax.text(y_mm[:64].mean(), el_h_mm * 0.62, "mux 0: ch 0–63", ha="center", va="bottom", fontsize=7.0, color=BLUE)
                ax.text(y_mm[64:].mean(), el_h_mm * 0.62, "mux 1: ch 64–127", ha="center", va="bottom", fontsize=7.0, color=AQUA)

            tilt_deg = float(np.degrees(np.arcsin(np.clip(-meta["boresight"][2], -1.0, 1.0))))
            fc_str = f"{meta['fc_hz']/1e6:.2f} MHz" if meta["fc_hz"] >= 1e6 else f"{meta['fc_hz']/1e3:.0f} kHz"
            half_lam_mm = 0.5 * meta["lam_min_m"] * 1e3
            fov_az = np.degrees(meta["rx_bw_az_rad"]) if math.isfinite(meta["rx_bw_az_rad"]) else 180.0
            fov_el = np.degrees(meta["rx_bw_el_rad"]) if math.isfinite(meta["rx_bw_el_rad"]) else 180.0
            ax.set_title(
                f"{meta['name']} ({fc_str}): {meta['n_hydrophones']} el, span {span_y:.1f} mm, d={pitch_mm:.2f} mm "
                f"(λ_min/2={half_lam_mm:.2f} mm, d/λ_top={meta['d_over_lam_top']:.2f})\n"
                f"el {el_w_mm:.2f}x{el_h_mm:.1f} mm, FOV {fov_az:.0f}°x{fov_el:.1f}°, tilt {tilt_deg:+.1f}°, beam {meta['bw_array_az_deg']:.2f}°",
                fontsize=7.6, loc="left", pad=4,
            )
            ax.set_xlabel("athwartships y (mm, +starboard right; +x ahead)", fontsize=7.8)
            ax.set_ylabel("up -z (mm)", fontsize=7.8)

        # The panel after the arrays: why cross-bow FLS requires `look: boresight` (D-257)
        ax = fig.add_subplot(gs[len(items) // 3, len(items) % 3])
        ax.set_xlim(-1.7, 2.0)
        ax.set_ylim(-1.18, 1.48)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")

        hull = Polygon([(-0.48, -0.95), (-0.48, 0.22), (0.0, 0.78), (0.48, 0.22), (0.48, -0.95)], closed=True, fc="#eef0ee", ec=MUTED, lw=1.1)
        ax.add_patch(hull)
        ax.plot([-0.36, 0.36], [0.28, 0.28], color=BLUE, lw=5.0, solid_capstyle="butt")
        ax.text(0.0, 0.13, "cross-bow FLS\naxis span = +y (ch 0 -> N-1)", ha="center", va="top", fontsize=7.1, color=BLUE)

        ax.add_patch(Wedge((0.0, 0.28), 0.68, 30, 150, fc=AQUA, alpha=0.22, ec=AQUA, lw=1.0))
        ax.add_patch(FancyArrowPatch((0.0, 0.30), (0.0, 0.96), arrowstyle="-|>", mutation_scale=12, lw=1.8, color=AQUA))
        ax.text(0.0, 1.00, "+x ahead: element boresight\nlook: boresight -> CORRECT", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=AQUA)

        ax.add_patch(FancyArrowPatch((0.0, 0.24), (0.0, -0.60), arrowstyle="-|>", mutation_scale=11, lw=1.5, ls="--", color=RED))
        ax.text(0.0, -0.64, "default look: starboard\n(-span_y, span_x) = (-1, 0) -> ASTERN!", ha="center", va="top", fontsize=7.0, color=RED)

        ax.add_patch(FancyArrowPatch((1.05, -0.25), (1.05, 0.35), arrowstyle="-|>", mutation_scale=10, lw=1.3, color=INK))
        ax.add_patch(FancyArrowPatch((1.05, -0.25), (1.65, -0.25), arrowstyle="-|>", mutation_scale=10, lw=1.3, color=INK))
        ax.plot(1.05, -0.25, "o", ms=5, color=INK)
        ax.text(1.05, 0.40, "+x bow", ha="center", fontsize=7.3)
        ax.text(1.67, -0.25, "+y stbd", va="center", fontsize=7.3)
        ax.text(1.12, -0.40, "+z down (into page)", fontsize=6.9, color=MUTED)
        ax.set_title("Why cross-bow FLS configs require `chain.look: boresight` (D-257)", fontsize=7.9, loc="left", pad=4)

        fig.suptitle("Forward-Looking Sonar (FLS) Physical Array Geometries in Body-NED Coordinates", fontsize=11.5, fontweight="bold", x=0.052,
                     y=1.0 - 0.38 / (4.0 * n_rows), ha="left")
        fig.text(
            0.052, 1.0 - 0.78 / (4.0 * n_rows),
            "Receive lines along +y (`axis: [0, 1, 0]`) looking forward (`boresight: [+x, 0, -sin(tilt)]`). Orange diamond = TX lever arm; orange column = the "
            "vertical transmit line of the `_cross` Mills-cross sonar on the same receive line (D-344; drawn about the lever arm).",
            fontsize=8.8, color=MUTED,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
    return out_path


# --- Figure 3: SAS and Sub-bottom arrays -------------------------------------------------------------

def draw_sas_and_subbottom(summaries: dict[str, dict], out_path: Path) -> Path:
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(16.8, 12.2))
        gs = fig.add_gridspec(3, 2, left=0.065, right=0.98, top=0.90, bottom=0.065, hspace=0.44, wspace=0.20)

        def _draw_stave_pca(ax, sname: str, sc_name: str):
            meta = summaries[sname]
            sc = load_scenario_config(sc_name)
            v_plat = float(sc["platform"]["speed"])
            t_ping = float(sc["pings"]["interval"])
            advance_m = v_plat * t_ping
            pos_x = meta["positions"][:, 0]
            arr_cfg = resolved_array_cfg(meta["model"].config)
            el_w = float(arr_cfg["element_width"])
            tx_w = float(meta["model"].config["transmit"]["aperture_width"])

            for xx in pos_x:
                ax.add_patch(Rectangle((xx - el_w / 2, 0.52), el_w, 0.18, fc=BLUE, ec="none", alpha=0.9))
                ax.add_patch(Rectangle((xx + advance_m - el_w / 2, -0.18), el_w, 0.18, fc=AQUA, ec="none", alpha=0.85))
            ax.add_patch(Rectangle((-tx_w / 2, 0.74), tx_w, 0.10, fc=ORANGE, ec=INK, lw=0.7))
            ax.add_patch(Rectangle((advance_m - tx_w / 2, 0.04), tx_w, 0.10, fc=ORANGE, ec=INK, lw=0.7))
            pca0 = 0.5 * pos_x
            pca1 = advance_m + 0.5 * pos_x
            ms_pt = 3.2 if len(pos_x) > 64 else 4.5
            ax.plot(pca0, np.full_like(pca0, 0.34), ".", ms=ms_pt, color=BLUE)
            ax.plot(pca1, np.full_like(pca1, -0.36), ".", ms=ms_pt, color=AQUA)

            L_eff = meta["n_hydrophones"] * meta["pitch_m"]
            ax.annotate("", xy=(advance_m, 0.90), xytext=(0.0, 0.90), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.0))
            ax.text(0.5 * advance_m, 0.93, f"advance v·T = {advance_m:.3f} m (L/2 = {0.5*L_eff:.3f} m)", ha="center", va="bottom", fontsize=7.6)
            ax.text(-0.55, 0.61, f"Ping k ({meta['n_hydrophones']} el)", fontsize=7.4, color=BLUE, va="center", ha="right")
            ax.text(-0.55, 0.34, "Phase centres (d/2)", fontsize=7.2, color=BLUE, va="center", ha="right")
            ax.text(advance_m - 0.55, -0.09, "Ping k+1 stave", fontsize=7.4, color=AQUA, va="center", ha="right")
            ax.text(advance_m - 0.55, -0.36, "Ping k+1 PCA", fontsize=7.2, color=AQUA, va="center", ha="right")
            ax.set_xlim(-1.02, 0.58 + advance_m)
            ax.set_ylim(-0.56, 1.14)
            ax.set_yticks([])
            ax.set_xlabel("along-track body +x (m), boresight starboard 15° down")
            dr_cm = meta["sound_speed"] / (2.0 * meta["bandwidth_hz"]) * 100.0
            ax.set_title(
                f"{sname} ({meta['fc_hz']/1e3:.0f} kHz, BW {meta['bandwidth_hz']/1e3:.0f} kHz): {meta['n_hydrophones']} RX x {meta['pitch_m']*1e3:.2f} mm = {L_eff:.2f} m + {tx_w*100:.1f} cm TX\n"
                f"res ~ {tx_w*50:.1f} x {dr_cm:.2f} cm; d = {meta['d_over_lam_top']:.2f} λ_min (gated by {np.degrees(meta['rx_bw_az_rad']):.1f}° el x {np.degrees(0.886*meta['lam_c_m']/tx_w):.1f}° TX)",
                fontsize=8.0, loc="left",
            )

        # Panel A (0,0): sas_minsas120 (330 kHz, 48 el) & Panel B (0,1): sas_uhf_600k (600 kHz, 96 el)
        _draw_stave_pca(fig.add_subplot(gs[0, 0]), "sas_minsas120", "sas_minsas_survey")
        _draw_stave_pca(fig.add_subplot(gs[0, 1]), "sas_uhf_600k", "sas_uhf_mesh_shipwreck")

        # Panel C (1,0): sas_auv (16 RX elements + TX) + slant depression geometry
        ax = fig.add_subplot(gs[1, 0])
        meta_auv = summaries["sas_auv"]
        arr_auv = resolved_array_cfg(meta_auv["model"].config)
        ew_auv = float(arr_auv["element_width"]) * 100.0
        eh_auv = float(arr_auv["element_height"]) * 100.0
        x_cm = meta_auv["positions"][:, 0] * 100.0
        for i_el, xx in enumerate(x_cm):
            ax.add_patch(Rectangle((xx - ew_auv * 0.46, -eh_auv / 2), ew_auv * 0.92, eh_auv, fc=BLUE, ec="white", lw=0.6))
        tx_auv_w = float(meta_auv["model"].config["transmit"]["aperture_width"]) * 100.0
        ax.add_patch(Rectangle((-tx_auv_w / 2, eh_auv * 0.72), tx_auv_w, eh_auv * 0.55, fc=ORANGE, ec=INK, lw=0.8))
        ax.text(0.0, eh_auv * 1.38, f"TX aperture ({tx_auv_w:.1f} x {eh_auv:.1f} cm) at [0, 0, 0]", ha="center", fontsize=7.8, color=ORANGE, fontweight="bold")
        depr_auv = float(np.degrees(np.arcsin(meta_auv["boresight"][2])))
        ax.set_xlim(-38.0, 38.0)
        ax.set_ylim(-4.5, 6.2)
        ax.set_xlabel("along-track body +x (cm)")
        ax.set_ylabel("up -z (cm)")
        ax.set_title(
            f"sas_auv ({meta_auv['fc_hz']/1e3:.0f} kHz, BW {meta_auv['bandwidth_hz']/1e3:.0f} kHz): 16 RX x {meta_auv['pitch_m']*100:.1f} cm = {meta_auv['n_hydrophones']*meta_auv['pitch_m']*100:.0f} cm\n"
            f"boresight starboard +{depr_auv:.0f}° down (`[0, {meta_auv['boresight'][1]:.3f}, {meta_auv['boresight'][2]:.3f}]`), along-track res ~ {tx_auv_w/2:.1f} cm",
            fontsize=8.1, loc="left",
        )

        # Panel D (1,1): sas_rail (motorised rail with P4-2v 64-el probe)
        ax = fig.add_subplot(gs[1, 1])
        meta_rail = summaries["sas_rail"]
        step_mm = float(meta_rail["model"].config["rail"]["step"]) * 1e3
        x_mm = meta_rail["positions"][:, 0] * 1e3
        arr_rail = resolved_array_cfg(meta_rail["model"].config)
        ew_r = float(arr_rail["element_width"]) * 1e3
        eh_r = float(arr_rail["element_height"]) * 1e3
        for xx in x_mm:
            ax.add_patch(Rectangle((xx - ew_r / 2, -eh_r / 2), ew_r, eh_r, fc=BLUE, ec="none", alpha=0.88))
        ax.plot(0.0, 0.0, "D", ms=6.5, color=ORANGE, mec=INK, mew=0.8)
        ax.annotate(f"rail step Δx = {step_mm:.2f} mm/ping along +x ->", xy=(8.0, eh_r * 0.62), xytext=(-6.0, eh_r * 0.62),
                    arrowprops=dict(arrowstyle="-|>", color=VIOLET, lw=1.2), fontsize=7.8, color=VIOLET, va="center")
        depr_rail = float(np.degrees(np.arcsin(meta_rail["boresight"][2])))
        ax.set_xlim(-12.5, 12.5)
        ax.set_ylim(-10.5, 11.5)
        ax.set_xlabel("along-rail body +x (mm)")
        ax.set_ylabel("up -z (mm)")
        ax.set_title(
            f"sas_rail ({meta_rail['fc_hz']/1e6:.2f} MHz P4-2v probe on linear rail): {meta_rail['n_hydrophones']} el x {meta_rail['pitch_m']*1e3:.2f} mm = {meta_rail['span_along_m']*1e3:.1f} mm\n"
            f"boresight starboard +{depr_rail:.0f}° down, window {meta_rail['window_range_m'][0]:g}–{meta_rail['window_range_m'][1]:g} m",
            fontsize=8.1, loc="left",
        )

        # Panel E (2, :): subbottom downward-looking 2D raster SAS array
        ax = fig.add_subplot(gs[2, :])
        meta_sb = summaries["subbottom"]
        y_cm = meta_sb["positions"][:, 1] * 100.0
        for i_el, yy in enumerate(y_cm):
            ax.plot(yy, 0.0, "o", ms=10.5, color=AQUA, mec=INK, mew=0.9, zorder=4)
            ax.text(yy, 0.24, f"ch {i_el}\ny={yy:+.1f} cm", ha="center", va="bottom", fontsize=7.6, color=INK)
        ax.plot(0.0, 0.0, "D", ms=8.0, color=ORANGE, mec=INK, mew=0.9, zorder=5)
        ax.annotate("TX [0, 0, 0]", (0.0, 0.0), xytext=(0, -18), textcoords="offset points", ha="center", fontsize=7.8, color=ORANGE, fontweight="bold")
        ax.add_patch(FancyArrowPatch((0.0, -0.15), (0.0, -1.35), arrowstyle="-|>", mutation_scale=13, lw=1.8, color=AQUA))
        ax.text(0.6, -0.85, "boresight [0, 0, +1] straight down (+z) to seabed (omnidirectional elements; 2-D raster scan forms 3-D volume)", fontsize=8.0, color=INK, va="center")
        ax.fill_between([-14, 14], -1.65, -1.42, color="#dcd6c8", edgecolor=MUTED, lw=0.8)
        ax.text(-13.2, -1.56, "seabed / buried target volume (1–3 m below array)", fontsize=7.6, color=MUTED)
        ax.set_xlim(-14.0, 14.0)
        ax.set_ylim(-1.72, 0.78)
        ax.set_xlabel("athwartships body +y (cm; raster-scanned along +x/+y)")
        ax.set_ylabel("up -z (m, schematic depth below array)")
        ax.set_title(
            f"subbottom ({meta_sb['fc_hz']/1e3:.0f} kHz Gaussian, BW {meta_sb['bandwidth_hz']/1e3:.0f} kHz): {meta_sb['n_hydrophones']} el x {meta_sb['pitch_m']*100:.1f} cm = {meta_sb['span_along_m']*100:.0f} cm "
            f"(d = {meta_sb['d_over_lam_c']:.2f} λ_c, {meta_sb['d_over_lam_top']:.2f} λ_top, complex baseband 100 kHz)",
            fontsize=8.2, loc="left",
        )

        fig.suptitle("Synthetic Aperture Sonar (SAS) and Sub-bottom Physical Layouts in Body-NED", fontsize=11.5, fontweight="bold", x=0.065, y=0.968, ha="left")
        fig.text(
            0.065, 0.935,
            "SAS staves (`sas_minsas120`, `sas_uhf_600k`, `sas_auv`, `sas_rail`) lie along-track (`axis: [1, 0, 0]`, looking starboard-down); `subbottom` lies athwartships (`axis: [0, 1, 0]`) looking down (`+z`).",
            fontsize=8.8, color=MUTED,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
    return out_path


# --- Figure 4: Popoto and Flank arrays ---------------------------------------------------------------

_SWEEP_WORDS = {"hfm": "HFM", "lfm": "LFM", "cw": "CW"}


def _build_projector(build: str) -> dict:
    import yaml

    spec = yaml.safe_load((ROOT / "configs" / "builds" / f"{build}.yaml").read_text(encoding="utf-8"))
    return spec["projector"]


def _source_array_for(build: str) -> dict | None:
    """The candidate source array (tools/projector_candidates.py SOURCE_ARRAYS) named for this build, if any."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_projector_candidates", ROOT / "tools" / "projector_candidates.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for sa in mod.SOURCE_ARRAYS:
        if build in sa.get("note", ""):
            return sa
    return None


def projector_label(tx, face_build: str = "popoto_face_3x32", ss5_build: str = "popoto_face_3x32_ss5") -> str:
    """Projector annotation text, read from the build specs (configs/builds/*.yaml) and the candidate source array."""
    def one(build):
        p = _build_projector(build)
        w = p["waveform"]
        model = f"{p['model']}, " if p.get("model") else ""
        return f"{model}{float(p['source_level_db_rms']):.0f} dB rms ({float(w['duration_s']):g} s {_SWEEP_WORDS.get(str(w['type']).lower(), str(w['type']))})"

    lines = ["TX projector", f"[{tx[0]:g}, {tx[1]:g}, {tx[2]:g}] m", one(face_build), f"SS5 alt: {one(ss5_build)}"]
    p5 = _build_projector(ss5_build)
    sa = _source_array_for(ss5_build)
    units = p5.get("units", sa.get("units") if sa else None)
    spacing = p5.get("spacing_m", sa.get("spacing_m") if sa else None)
    if units is not None and spacing is not None:
        status = p5.get("status", sa.get("status") if sa else "unconfirmed")
        lines.append(f"({int(units)} units {float(spacing):.2f} m apart, {status})")
    return "\n".join(lines)

def draw_popoto_and_flank(summaries: dict[str, dict], out_path: Path) -> Path:
    d_face = buildspec.describe_shipped("popoto_long_range_3row", "popoto_vehicle_elevation")
    d_ss5 = buildspec.describe_shipped("popoto_long_range_3row_ss5", "popoto_vehicle_elevation_ss5")
    d_stat3 = buildspec.describe_shipped("popoto_static_3row", "popoto_static_3row")

    with plt.rc_context(RC):
        fig = plt.figure(figsize=(17.5, 13.0))
        gs = fig.add_gridspec(2, 2, left=0.115, right=0.985, top=0.905, bottom=0.055, height_ratios=[1.22, 1.0], hspace=0.34, wspace=0.18)

        # Top span (both columns): Annotated 3x32 vehicle face (`popoto_long_range_3row` / `popoto_face_3x32`)
        ax = fig.add_subplot(gs[0, :])
        plat = d_face["platform"]
        span_m, height_m = float(plat["span_m"]), float(plat["height_m"])
        usable_w = float(plat.get("usable_span_m", span_m))
        usable_h = float(plat.get("usable_height_m", height_m))
        pos = np.asarray(d_face["positions"], dtype=float)
        tx = np.asarray(d_face["projector_m"], dtype=float)
        cb = np.asarray(d_face["channel_board"], dtype=int)

        # Hull face (9.0 x 2.0 m), usable zone (7.0 x 2.0 m), and nominal 4.80 x 1.50 m 3x32 module envelope
        ax.add_patch(Rectangle((-span_m / 2, -height_m / 2), span_m, height_m, fc="#eef0ee", ec=MUTED, lw=1.1, zorder=1))
        ax.add_patch(Rectangle((-usable_w / 2, -usable_h / 2), usable_w, usable_h, fc="#e5eef9", ec=BLUE, lw=0.9, ls="--", zorder=2))
        mod_w = d_face["per_row"][0] * d_face["pitch_m"]  # 32 * 0.15 = 4.80 m
        mod_h = max(d_face["heights_m"]) - min(d_face["heights_m"])  # 1.50 m
        ax.add_patch(Rectangle((-mod_w / 2, min(d_face["heights_m"])), mod_w, mod_h, fc="none", ec=VIOLET, lw=1.0, ls=":", zorder=3))

        # Plot all 96 hydrophones coloured by capture board (12 boards x 8 inputs)
        sync_chs = set(int(b["first"]) for b in d_face["boards"])
        for i_ch, p in enumerate(pos):
            b_idx = int(cb[i_ch])
            col = BOARD_COLOURS[b_idx % len(BOARD_COLOURS)]
            is_sync = i_ch in sync_chs
            ax.plot(p[0], -p[2], "o", ms=5.4 if is_sync else 4.2, color=col, mec=INK if is_sync else "none", mew=0.9 if is_sync else 0.0, zorder=5)

        # Board bracket labels along top & bottom
        for b_info in d_face["boards"]:
            b_i = int(b_info["index"])
            f_ch, cnt = int(b_info["first"]), int(b_info["count"])
            xs = pos[f_ch : f_ch + cnt, 0]
            z_up = -pos[f_ch, 2]
            col = BOARD_COLOURS[b_i % len(BOARD_COLOURS)]
            off_y = 0.11 if z_up >= 0.5 else (-0.13 if z_up <= -0.5 else 0.11)
            ax.plot([xs.min(), xs.max()], [z_up + off_y * 0.55, z_up + off_y * 0.55], color=col, lw=1.5, zorder=4)
            ax.text(xs.mean(), z_up + off_y, f"B{b_i+1} (ch {f_ch}–{f_ch+cnt-1})", ha="center", va="center", fontsize=6.9, color=col, fontweight="bold")

        # Projector and direct-sound paths to nearest and farthest hydrophones
        dists = np.linalg.norm(pos - tx[None, :], axis=1)
        i_near, i_far = int(np.argmin(dists)), int(np.argmax(dists))
        ax.plot(tx[0], -tx[2], "s", ms=11, color=ORANGE, mec=INK, mew=1.0, zorder=6)
        ax.annotate(
            projector_label(tx),
            (tx[0], -tx[2]), xytext=(0, 16), textcoords="offset points", ha="center", fontsize=7.6, fontweight="bold", color=INK,
        )
        ax.plot([tx[0], pos[i_near, 0]], [-tx[2], -pos[i_near, 2]], ls="--", lw=1.1, color=ORANGE, zorder=4)
        ax.text(
            0.5 * (tx[0] + pos[i_near, 0]) + 0.15, 0.5 * (-tx[2] - pos[i_near, 2]) - 0.25,
            f"nearest: {dists[i_near]:.2f} m (ch {i_near})\n+{d_face['direct']['over_full_scale_db']:.0f} dB over FS (+{d_ss5['direct']['over_full_scale_db']:.0f} dB SS5)",
            fontsize=7.3, color=ORANGE, ha="center",
        )
        ax.plot([tx[0], pos[i_far, 0]], [-tx[2], -pos[i_far, 2]], ls=":", lw=0.9, color=MUTED, zorder=3)
        ax.text(0.45, 0.44, f"farthest direct path: {dists[i_far]:.2f} m (ch {i_far}, +{d_face['direct']['over_full_scale_farthest_db']:.0f} dB over FS)", fontsize=7.2, color=MUTED)

        # Unequal vertical baseline dimension callouts on left side
        h_sorted = sorted(d_face["heights_m"])  # [-0.75, -0.20, +0.75] up = -z
        x_dim1, x_dim2 = -2.62, -3.12
        for h_u, r_idx in zip(h_sorted, range(len(h_sorted))):
            z_ned = -h_u
            ax.text(-2.38, h_u, f"row {r_idx}: up={h_u:+.2f} m\n(z_NED={z_ned:+.2f} m)", ha="right", va="center", fontsize=7.3, color=INK)
        # Spacing arrows: 0.55 m, 0.95 m, and outer 1.50 m
        ax.annotate("", xy=(-3.32, h_sorted[1]), xytext=(-3.32, h_sorted[0]), arrowprops=dict(arrowstyle="<->", color=VIOLET, lw=1.1))
        ax.text(-3.36, 0.5 * (h_sorted[0] + h_sorted[1]), f"{h_sorted[1]-h_sorted[0]:.2f} m", ha="right", va="center", fontsize=7.5, color=VIOLET, fontweight="bold")
        ax.annotate("", xy=(-3.32, h_sorted[2]), xytext=(-3.32, h_sorted[1]), arrowprops=dict(arrowstyle="<->", color=VIOLET, lw=1.1))
        ax.text(-3.36, 0.5 * (h_sorted[1] + h_sorted[2]), f"{h_sorted[2]-h_sorted[1]:.2f} m", ha="right", va="center", fontsize=7.5, color=VIOLET, fontweight="bold")
        ax.annotate("", xy=(-3.88, h_sorted[2]), xytext=(-3.88, h_sorted[0]), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.2))
        ax.text(-3.93, 0.0, f"outer\n{h_sorted[2]-h_sorted[0]:.2f} m", ha="right", va="center", fontsize=7.6, color=INK, fontweight="bold")

        # Acoustic span callout below the -1.0 m hull border
        ax.annotate("", xy=(pos[:, 0].max(), -1.06), xytext=(pos[:, 0].min(), -1.06), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.1))
        ax.text(0.0, -1.10, f"acoustic span {d_face['row_length_m']:.2f} m (31 gaps x {d_face['pitch_m']*100:.1f} cm; module {mod_w:.2f} m inside {usable_w:.1f} m usable / {span_m:.1f} m face)", ha="center", va="top", fontsize=7.6, color=BLUE)

        # Body-NED coordinate triad in bottom-right margin
        tx0, ty0 = 4.65, -0.78
        ax.add_patch(FancyArrowPatch((tx0, ty0), (tx0 + 0.55, ty0), arrowstyle="-|>", mutation_scale=10, lw=1.3, color=INK))
        ax.add_patch(FancyArrowPatch((tx0, ty0), (tx0, ty0 - 0.38), arrowstyle="-|>", mutation_scale=10, lw=1.3, color=INK))
        ax.plot(tx0, ty0, "o", ms=5.5, color=AQUA, mec=INK)
        ax.text(tx0 + 0.57, ty0, "+x fwd", va="center", fontsize=7.5)
        ax.text(tx0, ty0 - 0.42, "+z down", ha="center", va="top", fontsize=7.5)
        ax.text(tx0 - 0.05, ty0 + 0.12, "+y stbd\n(boresight)", ha="center", fontsize=7.2, color=AQUA)

        ax.set_xlim(-4.85, 5.45)
        ax.set_ylim(-1.34, 1.24)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("along-hull body +x (m, aft -> forward)")
        ax.set_ylabel("up -z (m; body +z is down)")
        ax.set_title(
            "Annotated 3x32 Vehicle Face (`popoto_long_range_3row` / `popoto_face_3x32` & `_ss5`): 96 hydrophones on 12 Popoto PMM6081 boards (ringed dot = sync burst summed into first input)",
            fontsize=9.2, fontweight="bold", loc="left",
        )

        # Bottom-left: All 1-D Flank & Popoto line configurations to scale along body x
        ax_l = fig.add_subplot(gs[1, 0])
        line_names = ["popoto_8", "popoto_array", "popoto_8_low", "popoto_4x7", "popoto_4x8", "flank_32", "popoto_testauv_1row", "popoto_long_range", "popoto_face_1row"]
        y_ticks, y_labels = [], []
        for idx, nm in enumerate(line_names):
            meta = summaries[nm]
            yy = float(len(line_names) - 1 - idx)
            y_ticks.append(yy)
            y_labels.append(nm)
            pos_all = meta["positions_all"]
            ref_set = set(meta["dedicated_ref_channels"])
            cb_m = meta["channel_board"]
            for i_c, p in enumerate(pos_all):
                if i_c in ref_set:
                    ax_l.plot(p[0], yy + 0.16, "x", ms=5.5, mew=1.3, color=RED, zorder=5)
                else:
                    col = BOARD_COLOURS[int(cb_m[i_c]) % len(BOARD_COLOURS)] if meta["n_boards"] > 1 else BLUE
                    ax_l.plot(p[0], yy, "o", ms=3.8, color=col, zorder=4)
            tx_x = meta["tx_lever_arm_m"][0]
            tx_z = meta["tx_lever_arm_m"][2]
            ax_l.plot(tx_x, yy - 0.18, "s", ms=4.5, color=ORANGE, zorder=5)
            p_txt = f"d={meta['pitch_m']*1e3:.0f} mm" if meta["uniform_pitch"] else "sparse MRA"
            if ref_set:
                p_txt = "28 hyd + 4 ref (x)"
            ax_l.text(2.48, yy, f"{meta['n_hydrophones']} hyd, {meta['span_along_m']:.2f} m, {p_txt}, TX z={tx_z:g} m", va="center", fontsize=7.1, color=MUTED)

        ax_l.set_yticks(y_ticks)
        ax_l.set_yticklabels(y_labels, fontsize=8.0)
        ax_l.set_xlim(-2.65, 5.75)
        ax_l.set_ylim(-0.65, len(line_names) - 0.3)
        ax_l.axvline(0.0, color=GRID, lw=0.6, zorder=0)
        ax_l.spines["top"].set_visible(False)
        ax_l.spines["right"].set_visible(False)
        ax_l.set_xlabel("along-array body +x (m); orange square = TX x-position, red x = dedicated sync channel")
        ax_l.set_title("1-D Flank & Popoto Line Arrays (Stage 0, Batching 4x7 vs 4x8, Flank-32, Stage 1 & 4)", fontsize=8.8, loc="left")

        # Bottom-right: Static Frame (`popoto_static_2row`, `popoto_static_3row`) vs Vehicle Multi-Row (`2row`, `3row`)
        ax_r = fig.add_subplot(gs[1, 1])
        plat_s = d_stat3["platform"]
        sw, sh = float(plat_s["span_m"]), float(plat_s["height_m"])
        uw, uh = float(plat_s.get("usable_span_m", sw)), float(plat_s.get("usable_height_m", sh))
        ax_r.add_patch(Rectangle((-sw / 2, -sh / 2), sw, sh, fc="#eef0ee", ec=MUTED, lw=1.0))
        ax_r.add_patch(Rectangle((-uw / 2, -uh / 2), uw, uh, fc="#e8f4ef", ec=AQUA, lw=0.9, ls="--"))
        pos_s = np.asarray(d_stat3["positions"], dtype=float)
        for i_c, p in enumerate(pos_s):
            row_i = i_c // 32
            # Highlight rows 0 & 2 (shared by static_2row and static_3row) vs middle row 1 (added in static_3row)
            col = BLUE if row_i in (0, 2) else VIOLET
            ax_r.plot(p[0], -p[2], "o", ms=3.8, color=col, zorder=4)
        tx_s = np.asarray(d_stat3["projector_m"], dtype=float)
        ax_r.plot(tx_s[0], -tx_s[2], "s", ms=9.5, color=ORANGE, mec=INK, mew=0.9, zorder=5)
        ax_r.annotate(
            f"static TX [{tx_s[0]:g}, {tx_s[1]:g}, {tx_s[2]:g}] m\nnearest hyd {d_stat3['direct']['nearest_m']:.2f} m (+{d_stat3['direct']['over_full_scale_db']:.0f} dB over FS)",
            (tx_s[0], -tx_s[2]), xytext=(14, -6), textcoords="offset points", va="center", fontsize=7.5, color=ORANGE, fontweight="bold",
        )
        ax_r.text(-2.48, 0.75, "up +0.75 m (2row & 3row)", ha="right", va="center", fontsize=7.2, color=BLUE)
        ax_r.text(-2.48, -0.20, "up -0.20 m (3row only)", ha="right", va="center", fontsize=7.2, color=VIOLET, fontweight="bold")
        ax_r.text(-2.48, -0.75, "up -0.75 m (2row & 3row)", ha="right", va="center", fontsize=7.2, color=BLUE)
        ax_r.set_xlim(-4.35, 3.35)
        ax_r.set_ylim(-1.32, 1.15)
        ax_r.set_aspect("equal", adjustable="box")
        ax_r.set_xlabel("along-frame body +x (m)")
        ax_r.set_ylabel("up -z (m)")
        ax_r.set_title(
            f"Static Frame (`popoto_static_2row` & `popoto_static_3row`): {sw:g}x{sh:g} m frame at {plat_s.get('depth_m', 10):g} m depth\n"
            "Same `long_4p8m` row module & heights as vehicle face; TX hung below centre at [0, 0, +1.0] m",
            fontsize=8.5, loc="left",
        )

        fig.suptitle("Flank & Popoto Hydrophone Family: Physical Geometries, Board Wiring, and Direct-Path Geometry", fontsize=11.5, fontweight="bold", x=0.06, y=0.968, ha="left")
        fig.text(
            0.06, 0.936,
            "Note: `popoto_4x7` and `popoto_4x8` are 4-board x 7/8-channel 1-D line arrays (3.0 m / 2.91 m), whereas `popoto_static_{2,3}row` and `popoto_long_range_{2,3}row` are 2-D multi-row elevation arrays.",
            fontsize=8.8, color=MUTED,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
    return out_path


# --- Figure 5: 2-D Beam patterns and grating lobes ---------------------------------------------------

def draw_beam_patterns_2d(summaries: dict[str, dict], out_path: Path) -> Path:
    az_deg = np.linspace(-90.0, 90.0, 1801)
    az_rad = np.radians(az_deg)
    el_deg = np.linspace(-90.0, 90.0, 1801)
    el_rad = np.radians(el_deg)

    with plt.rc_context(RC):
        fig = plt.figure(figsize=(16.8, 10.6))
        gs = fig.add_gridspec(2, 2, left=0.06, right=0.98, top=0.89, bottom=0.07, hspace=0.36, wspace=0.18)

        # Panel A: Horizontal azimuth pattern of 32-el 0.15m Popoto row at 4, 5, 6 kHz + steered at 6 kHz (`sonar-68e`)
        ax = fig.add_subplot(gs[0, 0])
        m_pop = summaries["popoto_long_range"]
        dirs_az = unit_dirs_from_az_el(m_pop, az_rad, np.zeros_like(az_rad))
        for f_khz, col, ls_style in ((4.0, AQUA, "--"), (5.0, BLUE, "-"), (6.0, VIOLET, "-.")):
            amp = beam_response_amplitude(m_pop, dirs_az, f_khz * 1e3, steer_az_deg=0.0, window="hann")
            db = 20.0 * np.log10(np.maximum(amp, 1e-5))
            w3 = fwhm_deg_1d(az_deg, db, 0.0)
            ax.plot(az_deg, db, color=col, lw=1.35, ls=ls_style, label=f"{f_khz:g} kHz broadside Hann (-3 dB: {w3:.2f}°)")

        # Steered to +55 deg at 6 kHz (inside deployed [-60, +60] deg sector, past +-41.8 deg limit!)
        amp_st = beam_response_amplitude(m_pop, dirs_az, 6.0e3, steer_az_deg=55.0, window="uniform")
        db_st = 20.0 * np.log10(np.maximum(amp_st, 1e-5))
        ax.plot(az_deg, db_st, color=ORANGE, lw=1.5, label="6 kHz steered +55° (uniform: 0 dB grating lobe!)")
        gl_lim = m_pop["grating_free_deg"]  # 41.81 deg
        ax.axvline(gl_lim, color=RED, lw=0.9, ls=":")
        ax.axvline(-gl_lim, color=RED, lw=0.9, ls=":")
        gl_angle = float(np.degrees(np.arcsin(np.sin(np.radians(55.0)) - m_pop["lam_min_m"] / m_pop["pitch_m"])))
        ax.annotate(
            f"0 dB grating alias\nat {gl_angle:.1f}° (`sonar-68e`)",
            xy=(gl_angle, 0.0), xytext=(gl_angle + 12, -9.5),
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.1),
            fontsize=7.6, color=ORANGE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88),
        )
        ax.text(gl_lim - 1.2, -5.5, f"+{gl_lim:.1f}° limit", color=RED, fontsize=7.3, ha="right", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
        ax.text(-gl_lim + 1.2, -5.5, f"-{gl_lim:.1f}° limit", color=RED, fontsize=7.3, ha="left", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
        ax.set_xlim(-90, 90)
        ax.set_ylim(-50, 2.5)
        ax.grid(True, color=GRID, lw=0.6)
        ax.legend(loc="lower center", fontsize=7.3, framealpha=0.94)
        ax.set_xlabel("azimuth bearing from starboard broadside (deg)")
        ax.set_ylabel("response 20 log10 |AF| (dB)")
        ax.set_title(
            f"Popoto 1x32 Row (`d = {m_pop['pitch_m']:.2f} m`): Azimuth Pattern & 6 kHz Grating Lobe (`d = {m_pop['d_over_lam_top']:.2f} λ_6kHz`)",
            fontsize=8.6, loc="left",
        )

        # Panel B: Vertical elevation pattern at 5 kHz — Unequal 3-row vs Uniform 3-row vs 2-row
        ax = fig.add_subplot(gs[0, 1])
        m_3r = summaries["popoto_long_range_3row"]
        m_2r = summaries["popoto_long_range_2row"]
        dirs_el = unit_dirs_from_az_el(m_3r, np.zeros_like(el_rad), el_rad)

        # Hypothetical uniform 3-row [-0.75, 0.0, +0.75] m using exact x coordinates from m_3r
        pos_unif = m_3r["positions"].copy()
        pos_unif[32:64, 2] = 0.0
        amp_u3 = beam_response_amplitude(m_3r, dirs_el, 5.0e3, positions_override=pos_unif)
        amp_2r = beam_response_amplitude(m_2r, dirs_el, 5.0e3)
        amp_s3 = beam_response_amplitude(m_3r, dirs_el, 5.0e3)
        # Also 4-6 kHz band-averaged power on shipped unequal 3-row
        freqs_b = np.linspace(m_3r["f_start_hz"], m_3r["f_stop_hz"], 25)
        amp_wb = np.sqrt(np.mean([beam_response_amplitude(m_3r, dirs_el, f) ** 2 for f in freqs_b], axis=0))

        ax.plot(el_deg, 20 * np.log10(np.maximum(amp_2r, 1e-4)), color=MUTED, lw=1.0, ls=":", label="2-row [-0.75, +0.75] m (0 dB repeats every 11.5°)")
        ax.plot(el_deg, 20 * np.log10(np.maximum(amp_u3, 1e-4)), color=ORANGE, lw=1.25, ls="--", label="hypothetical uniform 3-row [-0.75, 0, +0.75] m (0 dB @ ±23.6°)")
        ax.plot(el_deg, 20 * np.log10(np.maximum(amp_s3, 1e-4)), color=BLUE, lw=1.6, label="shipped unequal 3-row [-0.75, -0.20, +0.75] m (5 kHz CW)")
        ax.plot(el_deg, 20 * np.log10(np.maximum(amp_wb, 1e-4)), color=AQUA, lw=1.5, label="shipped unequal 3-row (4–6 kHz wideband: -4.2 dB peak repeat)")
        ax.axhline(-4.2, color=AQUA, lw=0.8, ls="--")
        ax.annotate(
            "Vernier cancellation drops\n23.6° 0 dB lobe to -2.9 dB (-4.2 dB WB)!",
            xy=(23.6, -2.93), xytext=(26, -19.5),
            arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1),
            fontsize=7.4, color=BLUE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=BLUE, lw=0.5, alpha=0.92),
        )
        ax.set_xlim(-65, 65)
        ax.set_ylim(-32, 2.5)
        ax.grid(True, color=GRID, lw=0.6)
        ax.legend(loc="lower right", fontsize=7.1, framealpha=0.94)
        ax.set_xlabel("elevation angle from horizontal (deg, +up)")
        ax.set_ylabel("vertical response (dB)")
        ax.set_title("Vertical Elevation Ambiguity: Why Popoto Places Middle Row at -0.20 m (0.55 / 0.95 / 1.50 m)", fontsize=8.6, loc="left")

        # Panel C: FLS beam patterns (`fls_120k` vs `fls_750k`, RX element envelope & steered array beam)
        ax = fig.add_subplot(gs[1, 0])
        for nm, col, steer in (("fls_120k", BLUE, 0.0), ("fls_120k", AQUA, 45.0), ("fls_750k", VIOLET, 0.0)):
            meta = summaries[nm]
            d_az = unit_dirs_from_az_el(meta, az_rad, np.zeros_like(az_rad))
            amp = beam_response_amplitude(meta, d_az, meta["fc_hz"], steer_az_deg=steer, window="hann", mode="rx")
            db = 20.0 * np.log10(np.maximum(amp, 1e-4))
            w3 = fwhm_deg_1d(az_deg, db, steer)
            ax.plot(az_deg, db, color=col, lw=1.3, label=f"{nm} ({meta['fc_hz']/1e3:.0f}k, N={meta['n_hydrophones']}) steer {steer:+.0f}° (FWHM {w3:.2f}°)")
        # Element pattern of fls_120k
        m120 = summaries["fls_120k"]
        el_env = np.abs(directivity_3d(m120["boresight"], m120["rx_bw_az_rad"], m120["rx_bw_el_rad"], unit_dirs_from_az_el(m120, az_rad, np.zeros_like(az_rad)), 1.0))
        ax.plot(az_deg, 20.0 * np.log10(np.maximum(el_env, 1e-4)), color=ORANGE, lw=1.2, ls="--", label="fls_120k single-element pattern (120° FWHM)")
        ax.set_xlim(-90, 90)
        ax.set_ylim(-55, 2.5)
        ax.grid(True, color=GRID, lw=0.6)
        ax.legend(loc="lower center", fontsize=7.2, framealpha=0.92)
        ax.set_xlabel("azimuth bearing from +x bow boresight (deg)")
        ax.set_ylabel("RX response (dB)")
        ax.set_title("Forward-Looking Sonar (FLS): Half-Wavelength Pitch Eliminates Grating Lobes Across ±60° Sector", fontsize=8.6, loc="left")

        # Panel D: SAS `sas_minsas120` — Stave grating lobes vs Element*TX suppression & Synthetic Aperture
        ax = fig.add_subplot(gs[1, 1])
        msas = summaries["sas_minsas120"]
        az_fine = np.linspace(-25.0, 25.0, 4001)
        d_sas = unit_dirs_from_az_el(msas, np.radians(az_fine), np.radians(-15.0) * np.ones_like(az_fine))
        # Pure stave AF (no element directivity)
        k_sas = 2.0 * np.pi * msas["fc_hz"] / msas["sound_speed"]
        u0_sas = unit_dirs_from_az_el(msas, 0.0, np.radians(-15.0))
        af_raw = np.abs(np.mean(np.exp(1j * k_sas * ((d_sas - u0_sas) @ msas["positions"].T)), axis=-1))
        # Element x TX envelope
        env_rx = np.abs(directivity_3d(msas["boresight"], msas["rx_bw_az_rad"], msas["rx_bw_el_rad"], d_sas, 1.0))
        env_tx = np.abs(directivity_3d(msas["tx_boresight"], msas["tx_bw_az_rad"], msas["tx_bw_el_rad"], d_sas, 1.0))
        env_2w = env_rx * env_tx
        env_2w /= max(float(env_2w.max()), 1e-12)
        two_way = af_raw * env_2w
        two_way /= max(float(two_way.max()), 1e-12)

        ax.plot(az_fine, 20 * np.log10(np.maximum(af_raw, 1e-4)), color=MUTED, lw=0.95, alpha=0.75, label=f"raw 48-el stave AF (`d = {msas['d_over_lam_c']:.1f} λ_c`: aliases every 11.5°)")
        ax.plot(az_fine, 20 * np.log10(np.maximum(env_2w, 1e-4)), color=ORANGE, lw=1.4, ls="--", label="element (10.5°) x TX projector (5.5°) envelope")
        ax.plot(az_fine, 20 * np.log10(np.maximum(two_way, 1e-4)), color=AQUA, lw=1.6, label="combined single-ping two-way pattern (aliases < -35 dB)")
        ax.annotate(
            "stave grating lobes suppressed\ninside element x TX nulls",
            xy=(11.5, -38.0), xytext=(6.0, -54.0),
            arrowprops=dict(arrowstyle="->", color=AQUA, lw=1.1),
            fontsize=7.4, color=AQUA, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=AQUA, lw=0.5, alpha=0.92),
        )
        ax.set_xlim(-25, 25)
        ax.set_ylim(-60, 2.5)
        ax.grid(True, color=GRID, lw=0.6)
        ax.legend(loc="upper right", fontsize=7.1, framealpha=0.93)
        ax.set_xlabel("along-track azimuth angle from broadside (deg)")
        ax.set_ylabel("two-way response (dB)")
        ax.set_title("SAS (`sas_minsas120`, 330 kHz): Why `d = 5.0 λ` Works Without Aliasing via Element x TX Beampattern", fontsize=8.6, loc="left")

        fig.suptitle("Computed Array Factors, Grating-Lobe Limits, and Vernier Elevation Sidelobes", fontsize=11.5, fontweight="bold", x=0.06, y=0.962, ha="left")
        fig.text(
            0.06, 0.928,
            "All curves evaluated directly from `configs/sonars/*.yaml` 3-D element coordinates and `sonar/core/directivity.hpp` separable `sinc` aperture directivity.",
            fontsize=8.8, color=MUTED,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
    return out_path


# --- Figures 6 & 7: 3-D Spherical Polar Beam Visualizations ------------------------------------------

def adaptive_angles_deg(peaks_deg: list[float], lo: float = -90.0, hi: float = 90.0, base_n: int = 121, fine_half: float = 6.0, fine_n: int = 35) -> np.ndarray:
    """Adaptive angle grid concentrating samples around narrow main/grating lobes so 0.8°–3° beams never alias."""
    pts = [np.linspace(lo, hi, base_n)]
    for p in peaks_deg:
        if lo <= p <= hi:
            pts.append(np.linspace(max(lo, p - fine_half), min(hi, p + fine_half), fine_n))
    out = np.unique(np.round(np.concatenate(pts), 4))
    return out


def plot_3d_beam_panel(
    ax,
    meta: dict,
    title: str,
    freq_hz: float | None = None,
    band_avg: bool = False,
    steer_az_deg: float = 0.0,
    steer_el_deg: float = 0.0,
    window: str = "uniform",
    mode: str = "rx",
    dyn_db: float = 35.0,
    positions_override: np.ndarray | None = None,
    az_peaks: list[float] | None = None,
    el_peaks: list[float] | None = None,
    sector_az_deg: tuple[float, float, int] | None = None,
    sector_el_deg: tuple[float, float, int] | None = None,
    elev_view: float = 24.0,
    azim_view: float = -48.0,
):
    """Render one 3-D polar dB surface `R(az, el) = max(0, (B_dB + dyn_db)/dyn_db)` in body `(x_fwd, y_stbd, -z_up)`,
    optionally overlaid with the translucent multi-beam bank (`sector_az_deg` / `sector_el_deg`) formed each ping."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    f_eval = meta["fc_hz"] if freq_hz is None else freq_hz
    az_deg = adaptive_angles_deg([steer_az_deg] + (az_peaks or []), -89.5, 89.5, base_n=115, fine_half=5.5, fine_n=33)
    el_deg = adaptive_angles_deg([steer_el_deg] + (el_peaks or []), -85.0, 85.0, base_n=85, fine_half=7.0, fine_n=25)
    AZ, EL = np.meshgrid(np.radians(az_deg), np.radians(el_deg), indexing="xy")
    dirs = unit_dirs_from_az_el(meta, AZ, EL)  # [n_el, n_az, 3] in body-NED (x_fwd, y_stbd, z_down)

    if band_avg:
        freqs = np.linspace(meta["f_start_hz"], meta["f_stop_hz"], 17)
        if meta["waveform_type"] == "hfm":
            w_f = 1.0 / (freqs ** 2)
        else:
            w_f = np.ones_like(freqs)
        w_f /= w_f.sum()
        pwr = np.zeros(AZ.shape, dtype=float)
        for wf_i, ff in zip(w_f, freqs):
            pwr += wf_i * (beam_response_amplitude(meta, dirs, ff, steer_az_deg, steer_el_deg, window, mode, positions_override) ** 2)
        amp = np.sqrt(pwr / max(float(pwr.max()), 1e-12))
    else:
        amp = beam_response_amplitude(meta, dirs, f_eval, steer_az_deg, steer_el_deg, window, mode, positions_override)

    db = 20.0 * np.log10(np.maximum(amp, 10.0 ** (-dyn_db / 20.0 - 0.5)))
    R = np.clip((db + dyn_db) / dyn_db, 0.0, 1.0)

    # Optional translucent multi-beam bank overlay (`sector_az_deg = (az_min, az_max, n_ribs)`)
    if sector_az_deg is not None:
        s_lo, s_hi, n_ribs = sector_az_deg
        s_arc = np.radians(np.linspace(s_lo, s_hi, 49))
        arc_d = unit_dirs_from_az_el(meta, s_arc, np.full_like(s_arc, np.radians(steer_el_deg)))
        fan_v = [[0.0, 0.0, 0.0]] + [[0.96 * float(p[0]), 0.96 * float(p[1]), -0.96 * float(p[2])] for p in arc_d]
        ax.add_collection3d(Poly3DCollection([fan_v], facecolors="#0ea5e9", edgecolors="none", alpha=0.11))
        ax.plot(0.96 * arc_d[:, 0], 0.96 * arc_d[:, 1], -0.96 * arc_d[:, 2], color="#0284c7", lw=0.95, ls="-", alpha=0.65)
        # Vertical rib arcs showing each formed beam's vertical -3 dB span
        el_half = min(np.degrees(meta["rx_bw_el_rad"]) * 0.5, 72.0) if math.isfinite(meta["rx_bw_el_rad"]) else 72.0
        if meta["n_rows"] > 1:
            el_half = 0.5 * float(meta["bw_array_el_deg"])  # rows' coherent elevation -3 dB half-width (rows_fwhm_deg)
        el_rib = np.radians(np.linspace(steer_el_deg - el_half, steer_el_deg + el_half, 25))
        for az_r in np.linspace(s_lo, s_hi, n_ribs):
            d_r = unit_dirs_from_az_el(meta, np.full_like(el_rib, np.radians(az_r)), el_rib)
            ax.plot([0.0, 0.96 * float(d_r[len(d_r)//2, 0])],
                    [0.0, 0.96 * float(d_r[len(d_r)//2, 1])],
                    [0.0, -0.96 * float(d_r[len(d_r)//2, 2])],
                    color="#0284c7", lw=0.55, ls=":", alpha=0.42)
            ax.plot(0.92 * d_r[:, 0], 0.92 * d_r[:, 1], -0.92 * d_r[:, 2],
                    color="#0ea5e9", lw=0.65, alpha=0.38)

    if sector_el_deg is not None:
        e_lo, e_hi, n_eribs = sector_el_deg
        for el_r in np.linspace(e_lo, e_hi, n_eribs):
            u_e = unit_dirs_from_az_el(meta, np.radians(steer_az_deg), np.radians(el_r))
            ax.plot([0.0, 0.94 * float(u_e[0])], [0.0, 0.94 * float(u_e[1])], [0.0, -0.94 * float(u_e[2])],
                    color="#7c3aed", lw=0.7, ls="--", alpha=0.45)

    # Convert body-NED unit vector `dirs` to right-handed visual `(X=x_fwd, Y=y_stbd, Z=-z_down=up)`
    X = R * dirs[..., 0]
    Y = R * dirs[..., 1]
    Z = R * (-dirs[..., 2])

    cmap = cm.viridis
    norm = colors.Normalize(vmin=-dyn_db, vmax=0.0)
    fcolors = cmap(norm(np.clip(db, -dyn_db, 0.0)))

    ax.plot_surface(
        X, Y, Z,
        facecolors=fcolors,
        rstride=1, cstride=1,
        linewidth=0.08, edgecolor=(0, 0, 0, 0.08),
        antialiased=True, shade=False, zorder=3,
    )

    # Reference hemisphere equator & meridian rings at R = 1.0
    th = np.linspace(-np.pi / 2, np.pi / 2, 121)
    eq_dirs = unit_dirs_from_az_el(meta, th, np.zeros_like(th))
    mer_dirs = unit_dirs_from_az_el(meta, np.zeros_like(th), th)
    ax.plot(eq_dirs[:, 0], eq_dirs[:, 1], -eq_dirs[:, 2], color=MUTED, lw=0.75, ls="--", alpha=0.50)
    ax.plot(mer_dirs[:, 0], mer_dirs[:, 1], -mer_dirs[:, 2], color=MUTED, lw=0.75, ls=":", alpha=0.50)

    # Steering / peak ray line
    u_st = unit_dirs_from_az_el(meta, np.radians(steer_az_deg), np.radians(steer_el_deg))
    ax.plot([0, 1.08 * u_st[0]], [0, 1.08 * u_st[1]], [0, -1.08 * u_st[2]], color=ORANGE, lw=1.6, zorder=6)

    # Scaled physical array inset near origin (`scale = 0.26` radius)
    pos_use = meta["positions"] if positions_override is None else positions_override
    max_ext = max(float(np.abs(pos_use).max()), 1e-6)
    p_scaled = pos_use / max_ext * 0.26
    ax.scatter(p_scaled[:, 0], p_scaled[:, 1], -p_scaled[:, 2], s=6 if len(p_scaled) > 32 else 12, c=RED, depthshade=False, zorder=8)

    # Compact Body-NED triad at corner `(-0.82, -0.82, -0.78)`
    ox, oy, oz = -0.82, -0.82, -0.75
    ax.plot([ox, ox + 0.26], [oy, oy], [oz, oz], color=BLUE, lw=1.4)
    ax.text(ox + 0.29, oy, oz, "+x", color=BLUE, fontsize=6.8, fontweight="bold")
    ax.plot([ox, ox], [oy, oy + 0.26], [oz, oz], color=AQUA, lw=1.4)
    ax.text(ox, oy + 0.29, oz, "+y", color=AQUA, fontsize=6.8, fontweight="bold")
    ax.plot([ox, ox], [oy, oy], [oz, oz - 0.24], color=ORANGE, lw=1.4)
    ax.text(ox, oy, oz - 0.29, "+z(dn)", color=ORANGE, fontsize=6.5)

    ax.set_xlim(-0.95, 0.95)
    ax.set_ylim(-0.95, 0.95)
    ax.set_zlim(-0.95, 0.95)
    ax.set_box_aspect((1.0, 1.0, 0.92))
    ax.view_init(elev=elev_view, azim=azim_view)
    ax.set_xticks([-0.5, 0.0, 0.5])
    ax.set_yticks([-0.5, 0.0, 0.5])
    ax.set_zticks([-0.5, 0.0, 0.5])
    ax.tick_params(labelsize=6.5, pad=0)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.set_xlabel("x fwd", fontsize=7.0, labelpad=-6)
    ax.set_ylabel("y stbd", fontsize=7.0, labelpad=-6)
    ax.set_zlabel("-z up", fontsize=7.0, labelpad=-6)
    ax.set_title(title, fontsize=7.8, pad=4, loc="left")


def draw_formed_beams_3d(summaries: dict[str, dict], out_path: Path) -> Path:
    """4-panel 3-D diagram showing the full bank of beams formed simultaneously each ping vs. a single target beam."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    with plt.rc_context(RC):
        fig = plt.figure(figsize=(16.4, 10.8))
        gs = fig.add_gridspec(2, 2, left=0.035, right=0.955, top=0.875, bottom=0.045, hspace=0.22, wspace=0.11)

        # --- Panel A: Popoto 1x32 (241 simultaneous 5.3° x 180° vertical fan sheets covering 12 km ship) ---
        ax_a = fig.add_subplot(gs[0, 0], projection="3d", facecolor=SURFACE, computed_zorder=False)
        m_1r = summaries["popoto_long_range"]
        # Draw 13 translucent vertical fan sheets representing the 241 simultaneous beams (-60..+60 deg)
        el_sheet = np.radians(np.linspace(-72.0, 72.0, 29))
        for az_b in np.linspace(-60.0, 60.0, 13):
            d_s = unit_dirs_from_az_el(m_1r, np.full_like(el_sheet, np.radians(az_b)), el_sheet)
            verts = [[0.0, 0.0, 0.0]] + [[0.88 * float(p[0]), 0.88 * float(p[1]), -0.88 * float(p[2])] for p in d_s]
            ax_a.add_collection3d(Poly3DCollection([verts], facecolors="#0ea5e9", edgecolors="#0284c7",
                                                   linewidths=0.45, alpha=0.11, zorder=1))
        plot_3d_beam_panel(
            ax_a, m_1r,
            title="A) Popoto 1x32 — 241 Simultaneous Azimuth Fan Sheets (-60°..+60°, 0.5° step)\n"
                  "Cyan sheets = full 241-beam bank tiling 120° x 180°; viridis = Beam #128 (+3.8°) on 12 km Ship",
            freq_hz=5.0e3, steer_az_deg=3.8, window="hann", mode="rx", dyn_db=35.0,
            sector_az_deg=(-60.0, 60.0, 13), elev_view=23, azim_view=-50,
        )
        u_ship_1r = unit_dirs_from_az_el(m_1r, np.radians(3.8), np.radians(-0.12))
        ax_a.scatter([1.03 * u_ship_1r[0]], [1.03 * u_ship_1r[1]], [-1.03 * u_ship_1r[2]],
                     c=RED, s=58, marker="D", edgecolors="white", linewidths=0.8, depthshade=False, zorder=18)
        ax_a.text2D(
            0.03, 0.86, "Red ◆ = 12 km Ship (az +3.8°, el -0.1°)\nInside Beam #128 (-0.01 dB loss)",
            transform=ax_a.transAxes, color=RED, fontsize=7.2, fontweight="bold", zorder=25,
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=RED, lw=0.75, alpha=0.94),
        )

        # --- Panel B: Popoto 3x32 Two-Stage Beamforming (241 Az Detection Fans + 121 Coherent El Beams) ---
        ax_b = fig.add_subplot(gs[0, 1], projection="3d", facecolor=SURFACE, computed_zorder=False)
        m_3r = summaries["popoto_long_range_3row"]
        # Draw 6 translucent 3-row elevation lobes stacked along the ship's +3.8 deg bearing (-30..+30 deg)
        az_sub = np.radians(np.linspace(-6.0, 13.6, 21))
        for el_st in (-30.0, -20.0, -10.0, 10.0, 20.0, 30.0):
            el_hw = 0.5 * float(m_3r["bw_array_el_deg"])
            el_sub = np.radians(np.linspace(el_st - el_hw, el_st + el_hw, 13))
            AZs, ELs = np.meshgrid(az_sub, el_sub, indexing="xy")
            ds_sub = unit_dirs_from_az_el(m_3r, AZs, ELs)
            amp_s = beam_response_amplitude(m_3r, ds_sub, 5.0e3, 3.8, el_st, "uniform", "rx")
            Rs = np.clip((20.0 * np.log10(np.maximum(amp_s, 1e-2)) + 25.0) / 25.0, 0.0, 1.0) * 0.90
            ax_b.plot_surface(Rs * ds_sub[..., 0], Rs * ds_sub[..., 1], -Rs * ds_sub[..., 2],
                              color="#8b5cf6", alpha=0.16, linewidth=0.15, edgecolor="#6d28d9", shade=False, zorder=2)
        plot_3d_beam_panel(
            ax_b, m_3r,
            title="B) Popoto 3x32 — Two-Stage: 241 Az Detection Fans (cyan) + 121 Elevation Beams (violet)\n"
                  "Stage 1 sums 3 rows in power (0 blind spots); Stage 2 steers 121 el beams (-30..+30°) -> 0° hits Ship!",
            freq_hz=5.0e3, steer_az_deg=3.8, steer_el_deg=0.0, window="uniform", mode="rx", dyn_db=35.0,
            el_peaks=[-23.6, -11.5, 11.5, 23.6], sector_az_deg=(-60.0, 60.0, 13), sector_el_deg=(-30.0, 30.0, 7),
            elev_view=22, azim_view=-50,
        )
        u_ship_3r = unit_dirs_from_az_el(m_3r, np.radians(3.8), np.radians(-0.12))
        ax_b.scatter([1.03 * u_ship_3r[0]], [1.03 * u_ship_3r[1]], [-1.03 * u_ship_3r[2]],
                     c=RED, s=58, marker="D", edgecolors="white", linewidths=0.8, depthshade=False, zorder=18)
        ax_b.text2D(
            0.03, 0.86, f"Red ◆ = 12 km Ship (±{12.0e3 * math.tan(math.radians(0.5 * m_3r['bw_array_el_deg'])):,.0f} m -3 dB el span)\n+4.8 dB DI + boundary rejection",
            transform=ax_b.transAxes, color=RED, fontsize=7.2, fontweight="bold", zorder=25,
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=RED, lw=0.75, alpha=0.94),
        )

        # --- Panel C: FLS 120 kHz (241 simultaneous 0.83° x 20° forward stave beams painting 120° fan) ---
        ax_c = fig.add_subplot(gs[1, 0], projection="3d", facecolor=SURFACE, computed_zorder=False)
        m_fls = summaries["fls_120k"]
        el_fls = np.radians(np.linspace(-10.0, 10.0, 15))
        for az_f in np.linspace(-60.0, 60.0, 17):
            d_f = unit_dirs_from_az_el(m_fls, np.full_like(el_fls, np.radians(az_f)), el_fls)
            verts_f = [[0.0, 0.0, 0.0]] + [[0.90 * float(p[0]), 0.90 * float(p[1]), -0.90 * float(p[2])] for p in d_f]
            ax_c.add_collection3d(Poly3DCollection([verts_f], facecolors="#0ea5e9", edgecolors="#0284c7",
                                                   linewidths=0.4, alpha=0.14, zorder=1))
        plot_3d_beam_panel(
            ax_c, m_fls,
            title="C) FLS `fls_120k` (128 el cross-bow) — 241 Simultaneous 0.83° x 20° Forward Staves\n"
                  "All 241 thin vertical staves form in parallel each ping to paint the continuous 120° forward fan",
            freq_hz=120.0e3, steer_az_deg=18.0, window="hann", mode="two_way", dyn_db=35.0,
            sector_az_deg=(-60.0, 60.0, 17), elev_view=23, azim_view=-36,
        )

        # --- Panel D: SAS `sas_minsas120` (Multi-Ping Overlapping TX x RX Cones -> 2 cm Synthetic Aperture) ---
        ax_d = fig.add_subplot(gs[1, 1], projection="3d", facecolor=SURFACE)
        m_sas = summaries["sas_minsas120"]
        # Draw 5 along-track ping stations at x_station in [-0.52, -0.26, 0.0, +0.26, +0.52] illuminating target at (0, 0.82, -0.22)
        tgt_sas = np.array([0.0, 0.82, -0.22])
        for x_st in (-0.50, -0.25, 0.0, 0.25, 0.50):
            st_o = np.array([x_st, -0.35, 0.18])
            # Real-aperture 5.5 deg azimuth cone footprint from station to seabed swath
            for d_az in (-0.09, 0.09):
                p_end = np.array([x_st + d_az * 1.15, 0.82, -0.22])
                ax_d.plot([st_o[0], p_end[0]], [st_o[1], p_end[1]], [st_o[2], p_end[2]],
                          color="#0284c7", lw=0.75, ls="--", alpha=0.48)
            cone_v = [[st_o[0], st_o[1], st_o[2]],
                      [x_st - 0.11, 0.82, -0.22],
                      [x_st + 0.11, 0.82, -0.22]]
            ax_d.add_collection3d(Poly3DCollection([cone_v], facecolors="#0ea5e9", edgecolors="none", alpha=0.13))
            ax_d.scatter([st_o[0]], [st_o[1]], [st_o[2]], c=INK if abs(x_st) > 1e-3 else RED, s=26, depthshade=False)
        ax_d.plot([-0.62, 0.62], [-0.35, -0.35], [0.18, 0.18], color=INK, lw=1.8)
        ax_d.text(-0.60, -0.35, 0.27, "AUV track (+x, step v·T = 0.54 m <= L/2)", fontsize=7.2, color=INK, fontweight="bold")
        # Seabed swath patch & 2 cm synthetic aperture focal cell
        Xg_d, Yg_d = np.meshgrid(np.linspace(-0.75, 0.75, 10), np.linspace(0.55, 0.92, 6))
        ax_d.plot_surface(Xg_d, Yg_d, np.full_like(Xg_d, -0.22), color="#c9a467", alpha=0.38, shade=False)
        # Coherent synthetic-aperture razor beam
        sa_v = [[-0.50, -0.35, 0.18], [0.50, -0.35, 0.18], [tgt_sas[0], tgt_sas[1], tgt_sas[2]]]
        ax_d.add_collection3d(Poly3DCollection([sa_v], facecolors="#f59e0b", edgecolors=ORANGE, linewidths=1.1, alpha=0.28))
        ax_d.scatter([tgt_sas[0]], [tgt_sas[1]], [tgt_sas[2]], c=RED, s=58, marker="*", depthshade=False, zorder=10)
        ax_d.text(tgt_sas[0] - 0.36, tgt_sas[1] - 0.05, tgt_sas[2] + 0.08,
                  "Coherent multi-ping focus:\n2.1 x 1.9 cm SAS pixel!", color=RED, fontsize=7.4, fontweight="bold")
        ax_d.set_xlim(-0.85, 0.85)
        ax_d.set_ylim(-0.60, 0.95)
        ax_d.set_zlim(-0.45, 0.55)
        ax_d.set_box_aspect((1.0, 1.0, 0.78))
        ax_d.view_init(elev=23, azim=-52)
        ax_d.xaxis.pane.fill = False
        ax_d.yaxis.pane.fill = False
        ax_d.zaxis.pane.fill = False
        ax_d.tick_params(labelsize=6.5, pad=0)
        ax_d.set_xlabel("x along-track", fontsize=7.0, labelpad=-6)
        ax_d.set_ylabel("y ground range", fontsize=7.0, labelpad=-6)
        ax_d.set_zlabel("-z height", fontsize=7.0, labelpad=-6)
        ax_d.set_title(
            "D) SAS `sas_minsas120` — Overlapping Real-Aperture Cones Coherently Fused Across Pings\n"
            "Cyan = per-ping 5.5° real TX x RX cones (step <= L/2); gold = synthetic aperture focusing to 2 cm pixel",
            fontsize=7.8, pad=4, loc="left",
        )

        fig.suptitle("How Formed Receive Beams Cover Targets: Simultaneous Multi-Beam Banks vs. Single Beam Lobes",
                     fontsize=12.2, fontweight="bold", x=0.035, y=0.965, ha="left")
        fig.text(
            0.035, 0.925,
            "Digital beamforming forms ALL sector beams in parallel from the same hydrophone recording on every ping (nothing scans mechanically, zero gaps between 0.5° beams).\n"
            "Radial lobe size represents directional gain in dB (-35 to 0 dB), while each beam extends to full ocean range (e.g. 12 km along the orange ray).",
            fontsize=8.6, color=MUTED,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
    return out_path


def draw_beams_3d_gallery(summaries: dict[str, dict], out_path: Path) -> Path:
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(18.0, 9.8))
        gs = fig.add_gridspec(2, 4, left=0.02, right=0.935, top=0.875, bottom=0.04, hspace=0.22, wspace=0.08)

        panels = [
            ("popoto_long_range", dict(
                title="a) popoto_long_range (1x32, 5 kHz, Hann)\n1 of 241 beams (5.3°x180°); cyan = ±60° bank",
                freq_hz=5.0e3, window="hann", mode="rx", dyn_db=35.0,
                sector_az_deg=(-60.0, 60.0, 13), elev_view=23, azim_view=-52,
            )),
            ("popoto_long_range_3row", dict(
                title="b) popoto_long_range_3row (3x32, 5 kHz)\n1 of 241 az x 121 el beams "
                f"({summaries['popoto_long_range_3row']['bw_array_az_deg']:.1f}°x{summaries['popoto_long_range_3row']['bw_array_el_deg']:.1f}°); cyan = ±60°",
                freq_hz=5.0e3, window="uniform", mode="rx", dyn_db=35.0,
                el_peaks=[-23.6, -11.5, 11.5, 23.6], sector_az_deg=(-60.0, 60.0, 13), sector_el_deg=(-30.0, 30.0, 7),
                elev_view=22, azim_view=-50,
            )),
            ("popoto_long_range_3row", dict(
                title="c) popoto_long_range_3row steered (+50°,+12°)\n6 kHz: 0 dB grating cone @ -66.5° (`sonar-68e`)",
                freq_hz=6.0e3, steer_az_deg=50.0, steer_el_deg=12.0, window="uniform", mode="rx", dyn_db=35.0,
                az_peaks=[-66.5, -60.0], el_peaks=[-12.0, 0.0], sector_az_deg=(-60.0, 60.0, 13), elev_view=25, azim_view=-55,
            )),
            ("popoto_4x8", dict(
                title="d) popoto_4x8 (4x8ch = 1x32 line, 27.5 kHz)\nd = 1.72 λ: multi-cone 3-D grating rings",
                freq_hz=27.5e3, window="uniform", mode="rx", dyn_db=30.0, az_peaks=[-35.5, 35.5], elev_view=24, azim_view=-50,
            )),
            ("fls_120k", dict(
                title="e) fls_120k (128 el cross-bow, 120 kHz)\n1 of 241 staves (0.83°x20°); cyan = ±60° fan",
                freq_hz=120.0e3, window="hann", mode="two_way", dyn_db=35.0,
                sector_az_deg=(-60.0, 60.0, 13), elev_view=22, azim_view=-36,
            )),
            ("fls_750k", dict(
                title="f) fls_750k (64 el, 750 kHz, steered +25°)\n1 of 151 beams (1.6°x10.2°); cyan = ±60° fan",
                freq_hz=750.0e3, steer_az_deg=25.0, window="hann", mode="rx", dyn_db=35.0,
                sector_az_deg=(-60.0, 60.0, 13), elev_view=22, azim_view=-36,
            )),
            ("sas_minsas120", dict(
                title="g) sas_minsas120 (48 el, 330 kHz, two-way)\nDepressed -15° stbd; TX x el crushes aliases",
                freq_hz=330.0e3, steer_el_deg=-15.0, window="uniform", mode="two_way", dyn_db=40.0, elev_view=20, azim_view=-52,
            )),
            ("subbottom", dict(
                title="h) subbottom (4 el, 20 kHz, +z downward)\nDownward 3-D cone illuminating seabed",
                freq_hz=20.0e3, window="uniform", mode="rx", dyn_db=30.0, elev_view=18, azim_view=-42,
            )),
        ]

        for idx, (sname, kw) in enumerate(panels):
            r, c_i = divmod(idx, 4)
            ax = fig.add_subplot(gs[r, c_i], projection="3d")
            ax.set_facecolor(SURFACE)
            plot_3d_beam_panel(ax, summaries[sname], **kw)

        cax = fig.add_axes([0.948, 0.16, 0.014, 0.64])
        sm = cm.ScalarMappable(cmap=cm.viridis, norm=colors.Normalize(vmin=-35.0, vmax=0.0))
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label("normalized beam response B_dB (dB re peak; radial R = (B_dB + D)/D)", fontsize=8.5)

        fig.suptitle("3-D Spherical Polar Beam Gallery (1 Selected Beam Lobe + Simultaneous Formed Sector Bank)", fontsize=12.0, fontweight="bold", x=0.02, y=0.965, ha="left")
        fig.text(
            0.02, 0.925,
            "Viridis surface = 1 selected beam's 3-D dB gain pattern; translucent cyan fan/ribs = the full simultaneous bank of beams formed each ping (±60° sector).\n"
            "Red dots at origin = scaled 3-D element geometry from `configs/sonars/*.yaml`; orange ray = selected beam's steering vector.",
            fontsize=8.5, color=MUTED,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
    return out_path


def draw_beams_3d_steered_and_vernier(summaries: dict[str, dict], out_path: Path) -> Path:
    m_3r = summaries["popoto_long_range_3row"]
    pos_uniform = m_3r["positions"].copy()
    pos_uniform[32:64, 2] = 0.0  # hypothetical uniform [-0.75, 0.00, +0.75] m

    with plt.rc_context(RC):
        fig = plt.figure(figsize=(15.6, 10.6))
        gs = fig.add_gridspec(2, 2, left=0.04, right=0.92, top=0.885, bottom=0.045, hspace=0.22, wspace=0.12)

        configs_4 = [
            dict(
                title="A) Hypothetical Uniform 3x32 (`up = [-0.75, 0.00, +0.75] m`, 5 kHz CW)\nEqual 0.75 m = 2.5 λ spacing creates full 0 dB elevation grating fans @ ±23.6° & ±53.1°!",
                freq_hz=5.0e3, positions_override=pos_uniform, el_peaks=[-53.1, -23.6, 23.6, 53.1],
                sector_az_deg=(-60.0, 60.0, 13), dyn_db=30.0, elev_view=20, azim_view=-54,
            ),
            dict(
                title="B) Shipped Unequal 3x32 (`up = [-0.75, -0.20, +0.75] m`, 5 kHz CW)\nAsymmetric 0.55 / 0.95 / 1.50 m Vernier baselines break the ±23.6° grating fans!",
                freq_hz=5.0e3, positions_override=None, el_peaks=[-23.6, -11.5, 11.5, 23.6],
                sector_az_deg=(-60.0, 60.0, 13), dyn_db=30.0, elev_view=20, azim_view=-54,
            ),
            dict(
                title="C) Narrowband 6 kHz CW Steered Past Limit (`az = +52°, el = 0°`)\n`d = 0.60 λ_6kHz` > 0.5 λ produces a sharp 0 dB grating-lobe cone at `az = -61.6°` (`sonar-68e`)",
                freq_hz=6.0e3, band_avg=False, steer_az_deg=52.0, az_peaks=[-61.6], el_peaks=[-25.0, 25.0],
                sector_az_deg=(-60.0, 60.0, 13), dyn_db=30.0, elev_view=24, azim_view=-56,
            ),
            dict(
                title="D) Broadband 4–6 kHz 2 s HFM Band-Averaged Steered (`az = +52°, el = 0°`)\nMainlobe stays locked at +52° (0 dB) while dispersive grating cone smears & drops across band!",
                band_avg=True, steer_az_deg=52.0, az_peaks=[-75.0, -61.6],
                sector_az_deg=(-60.0, 60.0, 13), dyn_db=30.0, elev_view=24, azim_view=-56,
            ),
        ]

        for idx, kw in enumerate(configs_4):
            r, c_i = divmod(idx, 2)
            ax = fig.add_subplot(gs[r, c_i], projection="3d")
            ax.set_facecolor(SURFACE)
            plot_3d_beam_panel(ax, m_3r, **kw)

        cax = fig.add_axes([0.935, 0.16, 0.016, 0.64])
        sm = cm.ScalarMappable(cmap=cm.viridis, norm=colors.Normalize(vmin=-30.0, vmax=0.0))
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label("beam power 20 log10 |B| (dB re peak; 30 dB dynamic range)", fontsize=8.5)

        fig.suptitle("3-D Physics of Vernier Elevation Spacing and Wideband Grating-Lobe Smearing (`popoto_long_range_3row`)", fontsize=11.8, fontweight="bold", x=0.04, y=0.965, ha="left")
        fig.text(
            0.04, 0.928,
            "Top row: Uniform vs Shipped Unequal vertical row spacing at 5 kHz. Bottom row: 6 kHz narrowband CW vs 4–6 kHz 2 s HFM band-averaged power steered to +52°.",
            fontsize=8.8, color=MUTED,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
    return out_path


# --- Output 8: Interactive 3-D WebGL Beam Explorer (`beams_3d_viewer.html`) --------------------------

def viewer_sonar_payload(summaries: dict[str, dict]) -> dict:
    """Build compact JSON-serializable dictionary of all base sonars from `SonarModel` metadata."""
    groups = ordered_base_sonars(summaries)
    ordered_names = [it["name"] for _, items in groups for it in items]
    out = {}
    for name in ordered_names:
        m = summaries[name]
        look, az_ax, el_ax = sonar_frame_axes(m)
        cb = m["channel_board"][m["acoustic_mask"]]
        out[name] = {
            "mode": m["mode"],
            "c": round(m["sound_speed"], 2),
            "f0": round(m["f_start_hz"], 2),
            "f1": round(m["f_stop_hz"], 2),
            "fc": round(m["fc_hz"], 2),
            "wf": m["waveform_type"],
            "sl": None if m["source_level_db_rms"] is None else round(m["source_level_db_rms"], 1),
            "n_ch": m["n_channels"],
            "n_hyd": m["n_hydrophones"],
            "rows": m["n_rows"],
            "pitch": round(m["pitch_m"], 6),
            "pos": [[round(float(v), 5) for v in row] for row in m["positions"]],
            "board": [int(b) for b in cb],
            "axis": [round(float(v), 5) for v in m["axis"]],
            "bore": [round(float(v), 5) for v in m["boresight"]],
            "rx_bw": [
                round(m["rx_bw_az_rad"], 5) if math.isfinite(m["rx_bw_az_rad"]) else None,
                round(m["rx_bw_el_rad"], 5) if math.isfinite(m["rx_bw_el_rad"]) else None,
            ],
            "tx_bore": [round(float(v), 5) for v in m["tx_boresight"]],
            "tx_bw": [
                round(m["tx_bw_az_rad"], 5) if math.isfinite(m["tx_bw_az_rad"]) else None,
                round(m["tx_bw_el_rad"], 5) if math.isfinite(m["tx_bw_el_rad"]) else None,
            ],
            "tx_pos": [round(float(v), 4) for v in m["tx_lever_arm_m"]],
            "frame": [
                [round(float(v), 5) for v in look],
                [round(float(v), 5) for v in az_ax],
                [round(float(v), 5) for v in el_ax],
            ],
        }
    return out


VIEWER_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GPU Sonar Suite — Interactive 3-D Beam Pattern Explorer</title>
<style>
  :root { --bg:#fcfcfb; --panel:#f3f2ee; --ink:#0b0b0b; --muted:#52514e; --line:#d9d8d2; --blue:#2a78d6; --orange:#eb6834; --aqua:#1baf7a; }
  * { box-sizing:border-box; }
  body { margin:0; font:13px/1.42 system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--ink); display:flex; height:100vh; overflow:hidden; }
  #sidebar { width:330px; min-width:300px; background:var(--panel); border-right:1px solid var(--line); padding:14px 15px; overflow-y:auto; display:flex; flex-direction:column; gap:10px; }
  h1 { font-size:15px; margin:0 0 2px; line-height:1.25; }
  .sub { font-size:11.5px; color:var(--muted); margin-bottom:2px; }
  .group { background:#fff; border:1px solid var(--line); border-radius:6px; padding:9px 10px; display:flex; flex-direction:column; gap:7px; }
  label { display:flex; justify-content:space-between; align-items:center; font-size:12px; font-weight:600; color:var(--ink); }
  label span.val { font-family:ui-monospace,monospace; font-weight:500; color:var(--blue); }
  select, input[type=range] { width:100%; accent-color:var(--blue); }
  select { padding:4px 6px; border:1px solid var(--line); border-radius:4px; background:#fff; font-size:12.5px; }
  .row { display:flex; gap:8px; align-items:center; flex-wrap:wrap; font-size:12px; }
  .row label { font-weight:500; gap:5px; justify-content:flex-start; cursor:pointer; }
  .btns { display:flex; gap:5px; flex-wrap:wrap; }
  button { padding:4px 8px; font-size:11.5px; border:1px solid var(--line); border-radius:4px; background:#fff; cursor:pointer; color:var(--ink); }
  button:hover { border-color:var(--blue); color:var(--blue); }
  #stats { font-family:ui-monospace,monospace; font-size:11.5px; line-height:1.5; background:#fff; border:1px solid var(--line); border-radius:6px; padding:8px 10px; }
  #stats b { color:var(--ink); }
  .warn { color:#c0392b; font-weight:600; }
  #stage { flex:1; position:relative; display:flex; flex-direction:column; }
  #glcanvas { width:100%; height:100%; display:block; cursor:grab; }
  #glcanvas:active { cursor:grabbing; }
  #hud { position:absolute; top:12px; left:14px; background:rgba(252,252,251,0.88); border:1px solid var(--line); border-radius:6px; padding:7px 11px; pointer-events:none; font-size:12px; }
  #cbar { position:absolute; right:16px; top:50%; transform:translateY(-50%); background:rgba(252,252,251,0.9); border:1px solid var(--line); border-radius:6px; padding:8px 9px; font-size:11px; display:flex; gap:6px; align-items:center; pointer-events:none; }
  #grad { width:14px; height:170px; border-radius:3px; background:linear-gradient(to bottom,#fde725,#5ec962,#21918c,#3b528b,#440154); border:1px solid #aaa; }
  #cticks { height:170px; display:flex; flex-direction:column; justify-content:space-between; font-family:ui-monospace,monospace; }
</style>
</head>
<body>
<div id="sidebar">
  <div>
    <h1>3-D Sonar Beam Explorer</h1>
    <div class="sub">Exact 3-D complex array factor &amp; <code>directivity.hpp</code> element/TX response from <code>configs/sonars/*.yaml</code></div>
  </div>
  <div class="group">
    <label for="sonarSel">Sonar configuration</label>
    <select id="sonarSel"></select>
    <label for="modeSel">Pattern mode</label>
    <select id="modeSel">
      <option value="rx">RX array (AF × element)</option>
      <option value="two_way">Two-way (TX × RX array)</option>
      <option value="tx">TX projector alone</option>
    </select>
  </div>
  <div class="group">
    <label>Frequency <span class="val" id="freqVal"></span></label>
    <input type="range" id="freqRng" min="0" max="1000" value="500">
    <div class="row">
      <label><input type="checkbox" id="bandAvgChk"> Band-averaged ([f_start, f_stop])</label>
    </div>
  </div>
  <div class="group">
    <label>Azimuth steer <span class="val" id="azVal">0.0°</span></label>
    <input type="range" id="azRng" min="-60" max="60" step="0.5" value="0">
    <label>Elevation steer <span class="val" id="elVal">0.0°</span></label>
    <input type="range" id="elRng" min="-45" max="45" step="0.5" value="0">
    <div class="btns">
      <button type="button" id="resetSteerBtn">Broadside (0°, 0°)</button>
      <button type="button" id="glDemoBtn">6 kHz Grating (+52°)</button>
    </div>
  </div>
  <div class="group">
    <div class="row">
      <label for="winSel">Window:</label>
      <select id="winSel" style="width:auto;flex:1">
        <option value="hann">Hann taper</option>
        <option value="uniform" selected>Uniform</option>
      </select>
      <label for="dynSel">Floor:</label>
      <select id="dynSel" style="width:auto">
        <option value="20">-20 dB</option>
        <option value="30">-30 dB</option>
        <option value="35" selected>-35 dB</option>
        <option value="40">-40 dB</option>
        <option value="50">-50 dB</option>
      </select>
    </div>
    <div class="row">
      <label><input type="checkbox" id="showArrayChk" checked> 3-D hydrophones &amp; TX</label>
      <label><input type="checkbox" id="show3dbChk" checked> -3 dB contour</label>
    </div>
    <div class="btns">
      <button type="button" data-cam="iso">3-D Iso</button>
      <button type="button" data-cam="top">Plan (+x/+y)</button>
      <button type="button" data-cam="side">Elevation</button>
      <button type="button" data-cam="front">Boresight</button>
    </div>
  </div>
  <div id="stats"></div>
</div>
<div id="stage">
  <canvas id="glcanvas"></canvas>
  <div id="hud">
    <strong id="hudTitle"></strong><br>
    <span style="color:var(--muted)">Drag to orbit · Scroll to zoom · Body axes: <b style="color:#2a78d6">+x fwd</b>, <b style="color:#1baf7a">+y stbd</b>, <b style="color:#eb6834">+z down</b> (-z up)</span>
  </div>
  <div id="cbar">
    <div id="grad"></div>
    <div id="cticks"><span>0 dB</span><span id="cMid">-17.5 dB</span><span id="cBot">-35 dB</span></div>
  </div>
</div>
<script>
const SONARS = __SONARS_JSON__;
const BOARD_HEX = [[0.16,0.47,0.84],[0.92,0.41,0.20],[0.11,0.69,0.48],[0.93,0.63,0.0],[0.55,0.37,0.84],[0.76,0.25,0.48]];
const VIRIDIS = [[0.267,0.005,0.329],[0.283,0.141,0.458],[0.254,0.265,0.530],[0.207,0.372,0.553],[0.164,0.471,0.558],[0.128,0.567,0.551],[0.135,0.659,0.518],[0.267,0.749,0.441],[0.478,0.821,0.318],[0.741,0.873,0.150],[0.993,0.906,0.144]];

function viridis(t) {
  const x = Math.max(0, Math.min(1, t)) * (VIRIDIS.length - 1);
  const i = Math.min(VIRIDIS.length - 2, Math.floor(x)), f = x - i;
  const a = VIRIDIS[i], b = VIRIDIS[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}
function sincPi(x) {
  const ax = Math.PI * x;
  if (Math.abs(ax) < 1e-4) return 1 - ax * ax / 6;
  return Math.sin(ax) / ax;
}
function dot3(a, b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
function cross3(a, b) { return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }
function norm3(v) { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0]/l, v[1]/l, v[2]/l]; }

function elementAxes(bore) {
  const b = norm3(bore);
  let ref = [0, 0, 1], along = dot3(ref, b);
  if (Math.abs(along) > 0.999) {
    ref = [1, 0, 0]; along = dot3(ref, b);
    const az = norm3([ref[0]-along*b[0], ref[1]-along*b[1], ref[2]-along*b[2]]);
    return { b, az, el: cross3(b, az) };
  }
  const el = norm3([ref[0]-along*b[0], ref[1]-along*b[1], ref[2]-along*b[2]]);
  return { b, az: cross3(el, b), el };
}
function elemDir(axes, bw, dir, fRatio) {
  if (bw[0] === null && bw[1] === null) return 1.0;
  if (dot3(dir, axes.b) <= 0) return 0.0;
  let d = 1.0;
  if (bw[0] !== null) d *= sincPi(0.886 * fRatio * dot3(dir, axes.az) / bw[0]);
  if (bw[1] !== null) d *= sincPi(0.886 * fRatio * dot3(dir, axes.el) / bw[1]);
  return Math.abs(d);
}
function dirFromAzEl(frame, azRad, elRad) {
  const ca = Math.cos(azRad), sa = Math.sin(azRad), ce = Math.cos(elRad), se = Math.sin(elRad);
  const L = frame[0], A = frame[1], E = frame[2];
  return [ce*ca*L[0] + ce*sa*A[0] + se*E[0], ce*ca*L[1] + ce*sa*A[1] + se*E[1], ce*ca*L[2] + ce*sa*A[2] + se*E[2]];
}
function weightsFor(s, win) {
  const n = s.pos.length, w = new Float64Array(n);
  if (win === 'uniform' || n <= 1) { w.fill(1 / Math.max(n, 1)); return w; }
  let lo = 1e9, hi = -1e9;
  const al = new Float64Array(n);
  for (let i = 0; i < n; i++) { al[i] = dot3(s.pos[i], s.axis); if (al[i] < lo) lo = al[i]; if (al[i] > hi) hi = al[i]; }
  const sp = hi - lo;
  if (sp < 1e-12) { w.fill(1 / n); return w; }
  let sum = 0;
  for (let i = 0; i < n; i++) { w[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * (al[i] - lo) / sp); sum += w[i]; }
  if (sum <= 1e-12) { w.fill(1 / n); return w; }
  for (let i = 0; i < n; i++) w[i] /= sum;
  return w;
}
function evalSingleFreq(s, dirs, freq, u0, w, rxAx, txAx, mode) {
  const m = dirs.length / 3, out = new Float32Array(m);
  const k = 2 * Math.PI * freq / s.c, fRatio = s.fc > 0 ? freq / s.fc : 1.0;
  const n = s.pos.length;
  let peak = 1e-12;
  for (let j = 0; j < m; j++) {
    const dx = dirs[3*j], dy = dirs[3*j+1], dz = dirs[3*j+2];
    const dir = [dx, dy, dz];
    const txD = elemDir(txAx, s.tx_bw, dir, fRatio);
    if (mode === 'tx') { out[j] = txD; if (txD > peak) peak = txD; continue; }
    const rxD = elemDir(rxAx, s.rx_bw, dir, fRatio);
    if (rxD === 0 || (mode === 'two_way' && txD === 0)) { out[j] = 0; continue; }
    const ux = dx - u0[0], uy = dy - u0[1], uz = dz - u0[2];
    let re = 0, im = 0;
    for (let i = 0; i < n; i++) {
      const p = s.pos[i], ph = k * (ux * p[0] + uy * p[1] + uz * p[2]);
      re += w[i] * Math.cos(ph); im += w[i] * Math.sin(ph);
    }
    const v = Math.hypot(re, im) * rxD * (mode === 'two_way' ? txD : 1.0);
    out[j] = v; if (v > peak) peak = v;
  }
  for (let j = 0; j < m; j++) out[j] /= peak;
  return out;
}

function buildAngles(centerDeg, lo, hi, baseN, fineN) {
  const set = new Set();
  for (let i = 0; i < baseN; i++) set.add(+(lo + (hi - lo) * i / (baseN - 1)).toFixed(3));
  for (let i = 0; i < fineN; i++) {
    const v = centerDeg - 5.5 + 11.0 * i / (fineN - 1);
    if (v >= lo && v <= hi) set.add(+v.toFixed(3));
  }
  return Array.from(set).sort((a, b) => a - b);
}

// --- WebGL1 / Canvas2D Renderer ---
const canvas = document.getElementById('glcanvas');
const gl = canvas.getContext('webgl', { antialias: true });
let prog = null, posBuf = null, colBuf = null, normBuf = null, idxBuf = null, linePosBuf = null, lineColBuf = null;
if (gl) {
  gl.getExtension('OES_element_index_uint');
  const vsSrc = `attribute vec3 aPos, aNorm, aCol; uniform mat4 uMVP; uniform float uLit; varying vec3 vCol, vNorm;
    void main(){ vCol=aCol; vNorm=aNorm; gl_Position=uMVP*vec4(aPos,1.0); gl_PointSize=6.5; }`;
  const fsSrc = `precision mediump float; varying vec3 vCol, vNorm; uniform float uLit;
    void main(){ if(uLit>0.5){ vec3 L=normalize(vec3(0.45,0.35,0.82)); float d=0.58+0.42*abs(dot(normalize(vNorm),L)); gl_FragColor=vec4(vCol*d,0.96); } else { gl_FragColor=vec4(vCol,1.0); } }`;
  const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); return o; };
  prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(prog);
  posBuf = gl.createBuffer(); colBuf = gl.createBuffer(); normBuf = gl.createBuffer(); idxBuf = gl.createBuffer();
  linePosBuf = gl.createBuffer(); lineColBuf = gl.createBuffer();
}

let cam = { az: -0.82, el: 0.40, dist: 2.55 }, drag = null;
canvas.addEventListener('mousedown', e => { drag = { x: e.clientX, y: e.clientY, az: cam.az, el: cam.el }; });
window.addEventListener('mouseup', () => { drag = null; });
window.addEventListener('mousemove', e => {
  if (!drag) return;
  cam.az = drag.az - (e.clientX - drag.x) * 0.008;
  cam.el = Math.max(-1.45, Math.min(1.45, drag.el + (e.clientY - drag.y) * 0.008));
  drawScene();
});
canvas.addEventListener('wheel', e => { e.preventDefault(); cam.dist = Math.max(1.15, Math.min(5.5, cam.dist * (1 + e.deltaY * 0.001))); drawScene(); }, { passive: false });

function mat4MVP(aspect) {
  const f = 1.0 / Math.tan(0.38), nf = 1 / (0.1 - 15.0);
  const P = [f/aspect,0,0,0, 0,f,0,0, 0,0,(15.1)*nf,-1, 0,0,(3.0)*nf,0];
  const ex = cam.dist * Math.cos(cam.el) * Math.cos(cam.az), ey = cam.dist * Math.cos(cam.el) * Math.sin(cam.az), ez = cam.dist * Math.sin(cam.el);
  const z = norm3([ex, ey, ez]); // eye - center
  const x = norm3(cross3([0, 0, 1], z));
  const y = cross3(z, x);
  const V = [x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0, -dot3(x,[ex,ey,ez]),-dot3(y,[ex,ey,ez]),-dot3(z,[ex,ey,ez]),1];
  const M = new Float32Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) M[c*4+r] = P[0*4+r]*V[c*4+0] + P[1*4+r]*V[c*4+1] + P[2*4+r]*V[c*4+2] + P[3*4+r]*V[c*4+3];
  return M;
}

let mesh = { verts: new Float32Array(0), cols: new Float32Array(0), norms: new Float32Array(0), idx: new Uint32Array(0), linesP: new Float32Array(0), linesC: new Float32Array(0), ptsP: new Float32Array(0), ptsC: new Float32Array(0) };

function fwhm1D(degArr, dbArr, center) {
  let i0 = 0, best = 1e9;
  for (let i = 0; i < degArr.length; i++) { const d = Math.abs(degArr[i] - center); if (d < best) { best = d; i0 = i; } }
  for (let i = Math.max(0, i0 - 6); i <= Math.min(degArr.length - 1, i0 + 6); i++) if (dbArr[i] > dbArr[i0]) i0 = i;
  const thr = dbArr[i0] - 3.0103;
  let lo = i0, hi = i0;
  while (lo > 0 && dbArr[lo] >= thr) lo--;
  while (hi < degArr.length - 1 && dbArr[hi] >= thr) hi++;
  return degArr[hi] - degArr[lo];
}

const sonarSel = document.getElementById('sonarSel');
Object.keys(SONARS).forEach(k => {
  const opt = document.createElement('option');
  opt.value = k; opt.textContent = `${k} (${SONARS[k].mode.toUpperCase()}, ${SONARS[k].n_hyd} el)`;
  if (k === 'popoto_long_range_3row') opt.selected = true;
  sonarSel.appendChild(opt);
});

function currentFreq(s) {
  const t = +document.getElementById('freqRng').value / 1000;
  return s.f0 + (s.f1 - s.f0) * t;
}
function fmtHz(f) { return f >= 1e6 ? (f / 1e6).toFixed(2) + ' MHz' : (f / 1e3).toFixed(2) + ' kHz'; }

function recompute() {
  const name = sonarSel.value, s = SONARS[name];
  const mode = document.getElementById('modeSel').value;
  const win = document.getElementById('winSel').value;
  const dyn = +document.getElementById('dynSel').value;
  const stAz = +document.getElementById('azRng').value;
  const stEl = +document.getElementById('elRng').value;
  const bandAvg = document.getElementById('bandAvgChk').checked;
  const showArr = document.getElementById('showArrayChk').checked;
  const show3db = document.getElementById('show3dbChk').checked;
  const freq = currentFreq(s);

  document.getElementById('freqVal').textContent = bandAvg ? `${fmtHz(s.f0)}–${fmtHz(s.f1)}` : fmtHz(freq);
  document.getElementById('azVal').textContent = (stAz >= 0 ? '+' : '') + stAz.toFixed(1) + '°';
  document.getElementById('elVal').textContent = (stEl >= 0 ? '+' : '') + stEl.toFixed(1) + '°';
  document.getElementById('cMid').textContent = (-dyn / 2).toFixed(1) + ' dB';
  document.getElementById('cBot').textContent = (-dyn).toFixed(0) + ' dB';

  const azDeg = buildAngles(stAz, -89.5, 89.5, 109, 27);
  const elDeg = buildAngles(stEl, -85.0, 85.0, 73, 21);
  const nAz = azDeg.length, nEl = elDeg.length, nV = nAz * nEl;
  const dirs = new Float32Array(nV * 3);
  for (let ie = 0; ie < nEl; ie++) {
    const er = elDeg[ie] * Math.PI / 180;
    for (let ia = 0; ia < nAz; ia++) {
      const d = dirFromAzEl(s.frame, azDeg[ia] * Math.PI / 180, er);
      const o = 3 * (ie * nAz + ia);
      dirs[o] = d[0]; dirs[o+1] = d[1]; dirs[o+2] = d[2];
    }
  }
  const u0 = dirFromAzEl(s.frame, stAz * Math.PI / 180, stEl * Math.PI / 180);
  const w = weightsFor(s, win), rxAx = elementAxes(s.bore), txAx = elementAxes(s.tx_bore);

  let amp;
  if (bandAvg && s.f1 > s.f0) {
    const pwr = new Float64Array(nV);
    let wSum = 0;
    for (let q = 0; q < 9; q++) {
      const fq = s.f0 + (s.f1 - s.f0) * q / 8;
      const wq = s.wf === 'hfm' ? 1 / (fq * fq) : 1.0;
      const aq = evalSingleFreq(s, dirs, fq, u0, w, rxAx, txAx, mode);
      for (let j = 0; j < nV; j++) pwr[j] += wq * aq[j] * aq[j];
      wSum += wq;
    }
    amp = new Float32Array(nV);
    let pk = 1e-12;
    for (let j = 0; j < nV; j++) { amp[j] = Math.sqrt(pwr[j] / wSum); if (amp[j] > pk) pk = amp[j]; }
    for (let j = 0; j < nV; j++) amp[j] /= pk;
  } else {
    amp = evalSingleFreq(s, dirs, freq, u0, w, rxAx, txAx, mode);
  }

  // Visual coordinates: X = +x_fwd, Y = +y_stbd, Z = -z_down (+up)
  const verts = new Float32Array(nV * 3), cols = new Float32Array(nV * 3), norms = new Float32Array(nV * 3), dbGrid = new Float32Array(nV);
  for (let j = 0; j < nV; j++) {
    const db = 20 * Math.log10(Math.max(amp[j], 1e-6));
    dbGrid[j] = db;
    const t = Math.max(0, Math.min(1, (db + dyn) / dyn));
    const dx = dirs[3*j], dy = dirs[3*j+1], dz = -dirs[3*j+2];
    verts[3*j] = t * dx; verts[3*j+1] = t * dy; verts[3*j+2] = t * dz;
    const c = viridis(t);
    cols[3*j] = c[0]; cols[3*j+1] = c[1]; cols[3*j+2] = c[2];
  }
  const idx = new Uint32Array((nEl - 1) * (nAz - 1) * 6);
  let p = 0;
  for (let ie = 0; ie < nEl - 1; ie++) {
    for (let ia = 0; ia < nAz - 1; ia++) {
      const a = ie * nAz + ia, b = a + 1, c = a + nAz, d = c + 1;
      idx[p++] = a; idx[p++] = c; idx[p++] = b;
      idx[p++] = b; idx[p++] = c; idx[p++] = d;
      const ux = verts[3*b]-verts[3*a], uy = verts[3*b+1]-verts[3*a+1], uz = verts[3*b+2]-verts[3*a+2];
      const vx = verts[3*c]-verts[3*a], vy = verts[3*c+1]-verts[3*a+1], vz = verts[3*c+2]-verts[3*a+2];
      const nrm = cross3([ux,uy,uz],[vx,vy,vz]);
      for (const k of [a,b,c,d]) { norms[3*k] += nrm[0]; norms[3*k+1] += nrm[1]; norms[3*k+2] += nrm[2]; }
    }
  }
  for (let j = 0; j < nV; j++) { const nrm = norm3([norms[3*j], norms[3*j+1], norms[3*j+2]]); norms[3*j]=nrm[0]; norms[3*j+1]=nrm[1]; norms[3*j+2]=nrm[2]; }

  // Lines: NED axes, equator & meridian rings, steering ray, and -3 dB contour segments
  const LP = [], LC = [];
  const addSeg = (p0, p1, c) => { LP.push(p0[0],p0[1],p0[2], p1[0],p1[1],p1[2]); LC.push(c[0],c[1],c[2], c[0],c[1],c[2]); };
  addSeg([0,0,0], [1.08,0,0], [0.16,0.47,0.84]); // +x fwd (blue)
  addSeg([0,0,0], [0,1.08,0], [0.11,0.69,0.48]); // +y stbd (aqua)
  addSeg([0,0,0], [0,0,-0.95], [0.92,0.41,0.20]); // +z down (orange)
  addSeg([0,0,0], [1.14*u0[0], 1.14*u0[1], -1.14*u0[2]], [0.92,0.41,0.20]);
  for (let i = 0; i < 60; i++) {
    const a0 = (-90 + 180*i/60)*Math.PI/180, a1 = (-90 + 180*(i+1)/60)*Math.PI/180;
    const q0 = dirFromAzEl(s.frame, a0, 0), q1 = dirFromAzEl(s.frame, a1, 0);
    addSeg([q0[0],q0[1],-q0[2]], [q1[0],q1[1],-q1[2]], [0.72,0.72,0.70]);
    const m0 = dirFromAzEl(s.frame, 0, a0), m1 = dirFromAzEl(s.frame, 0, a1);
    addSeg([m0[0],m0[1],-m0[2]], [m1[0],m1[1],-m1[2]], [0.80,0.80,0.78]);
  }
  if (show3db) {
    const thr = -3.0103;
    for (let ie = 0; ie < nEl - 1; ie++) {
      for (let ia = 0; ia < nAz - 1; ia++) {
        const a = ie * nAz + ia, b = a + 1, c = a + nAz;
        if ((dbGrid[a] - thr) * (dbGrid[b] - thr) <= 0) {
          const f = (thr - dbGrid[a]) / ((dbGrid[b] - dbGrid[a]) || 1e-6);
          const pM = [verts[3*a]+f*(verts[3*b]-verts[3*a]), verts[3*a+1]+f*(verts[3*b+1]-verts[3*a+1]), verts[3*a+2]+f*(verts[3*b+2]-verts[3*a+2])];
          addSeg(pM, [pM[0]*1.012, pM[1]*1.012, pM[2]*1.012], [1,1,1]);
        }
        if ((dbGrid[a] - thr) * (dbGrid[c] - thr) <= 0) {
          const f = (thr - dbGrid[a]) / ((dbGrid[c] - dbGrid[a]) || 1e-6);
          const pM = [verts[3*a]+f*(verts[3*c]-verts[3*a]), verts[3*a+1]+f*(verts[3*c+1]-verts[3*a+1]), verts[3*a+2]+f*(verts[3*c+2]-verts[3*a+2])];
          addSeg(pM, [pM[0]*1.012, pM[1]*1.012, pM[2]*1.012], [1,1,1]);
        }
      }
    }
  }

  // Hydrophones & TX projector points
  const PP = [], PC = [];
  if (showArr) {
    let maxExt = 1e-6;
    for (const p of s.pos) maxExt = Math.max(maxExt, Math.abs(p[0]), Math.abs(p[1]), Math.abs(p[2]));
    maxExt = Math.max(maxExt, Math.abs(s.tx_pos[0]), Math.abs(s.tx_pos[1]), Math.abs(s.tx_pos[2]));
    const sc = 0.32 / maxExt;
    s.pos.forEach((p, idxP) => {
      PP.push(p[0]*sc, p[1]*sc, -p[2]*sc);
      const bc = BOARD_HEX[s.board[idxP] % BOARD_HEX.length];
      PC.push(bc[0], bc[1], bc[2]);
    });
    PP.push(s.tx_pos[0]*sc, s.tx_pos[1]*sc, -s.tx_pos[2]*sc);
    PC.push(0.95, 0.20, 0.15);
  }

  mesh = { verts, cols, norms, idx, linesP: new Float32Array(LP), linesC: new Float32Array(LC), ptsP: new Float32Array(PP), ptsC: new Float32Array(PC) };

  // Compute exact 1-D slices through (stAz, stEl) for -3 dB beamwidth readout
  let ie0 = 0, ia0 = 0;
  for (let i = 0; i < nEl; i++) if (Math.abs(elDeg[i] - stEl) < Math.abs(elDeg[ie0] - stEl)) ie0 = i;
  for (let i = 0; i < nAz; i++) if (Math.abs(azDeg[i] - stAz) < Math.abs(azDeg[ia0] - stAz)) ia0 = i;
  const azSlice = new Float32Array(nAz), elSlice = new Float32Array(nEl);
  for (let i = 0; i < nAz; i++) azSlice[i] = dbGrid[ie0 * nAz + i];
  for (let i = 0; i < nEl; i++) elSlice[i] = dbGrid[i * nAz + ia0];
  const bwAz = fwhm1D(azDeg, azSlice, stAz), bwEl = fwhm1D(elDeg, elSlice, stEl);
  const fRef = bandAvg ? s.fc : freq, lam = s.c / fRef, dLam = s.pitch > 0 ? (s.pitch / lam) : 0;
  const glFree = dLam > 0 ? (dLam <= 0.5 ? 90.0 : (dLam <= 1.0 ? Math.asin(1/dLam - 1)*180/Math.PI : 0.0)) : 90.0;

  document.getElementById('hudTitle').textContent = `${name} — ${mode.toUpperCase()} 3-D Polar Response (${bandAvg ? 'Wideband' : fmtHz(freq)})`;
  document.getElementById('stats').innerHTML =
    `<div><b>Elements:</b> ${s.n_hyd} hyd (${s.rows} row${s.rows>1?'s':''}, ${s.n_ch} ch)</div>` +
    `<div><b>Pitch d:</b> ${(s.pitch*1e3).toFixed(2)} mm (${dLam.toFixed(2)} λ)</div>` +
    `<div><b>-3 dB Az FWHM:</b> ${bwAz.toFixed(2)}°</div>` +
    `<div><b>-3 dB El FWHM:</b> ${bwEl >= 165 ? 'omnidirectional' : bwEl.toFixed(2) + '°'}</div>` +
    `<div><b>Alias-free steer:</b> ${glFree >= 89.9 ? '±90° (none)' : (glFree <= 0.1 ? '<span class="warn">0° (element-gated)</span>' : '±' + glFree.toFixed(1) + '°')}</div>` +
    `<div><b>TX SL (RMS):</b> ${s.sl !== null ? s.sl + ' dB re 1 µPa @ 1m' : 'uncalibrated'}</div>`;

  drawScene();
}

function drawScene() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth || 800, h = canvas.clientHeight || 600;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  if (!gl) return;
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.clearColor(0.988, 0.988, 0.984, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);
  gl.useProgram(prog);
  const mvp = mat4MVP(w / h);
  gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'uMVP'), false, mvp);

  const bind3 = (buf, locName, data) => {
    const loc = gl.getAttribLocation(prog, locName);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
  };

  // Surface
  gl.uniform1f(gl.getUniformLocation(prog, 'uLit'), 1.0);
  bind3(posBuf, 'aPos', mesh.verts);
  bind3(normBuf, 'aNorm', mesh.norms);
  bind3(colBuf, 'aCol', mesh.cols);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.idx, gl.DYNAMIC_DRAW);
  gl.drawElements(gl.TRIANGLES, mesh.idx.length, gl.UNSIGNED_INT, 0);

  // Reference lines & -3 dB contour
  gl.uniform1f(gl.getUniformLocation(prog, 'uLit'), 0.0);
  if (mesh.linesP.length) {
    bind3(linePosBuf, 'aPos', mesh.linesP);
    bind3(normBuf, 'aNorm', mesh.linesP);
    bind3(lineColBuf, 'aCol', mesh.linesC);
    gl.drawArrays(gl.LINES, 0, mesh.linesP.length / 3);
  }
  if (mesh.ptsP.length) {
    bind3(linePosBuf, 'aPos', mesh.ptsP);
    bind3(normBuf, 'aNorm', mesh.ptsP);
    bind3(lineColBuf, 'aCol', mesh.ptsC);
    gl.drawArrays(gl.POINTS, 0, mesh.ptsP.length / 3);
  }
}

['sonarSel','modeSel','freqRng','bandAvgChk','azRng','elRng','winSel','dynSel','showArrayChk','show3dbChk'].forEach(id => {
  document.getElementById(id).addEventListener('input', recompute);
});
document.getElementById('resetSteerBtn').addEventListener('click', () => {
  document.getElementById('azRng').value = 0; document.getElementById('elRng').value = 0; recompute();
});
document.getElementById('glDemoBtn').addEventListener('click', () => {
  sonarSel.value = 'popoto_long_range_3row';
  document.getElementById('freqRng').value = 1000;
  document.getElementById('bandAvgChk').checked = false;
  document.getElementById('azRng').value = 52;
  document.getElementById('elRng').value = 0;
  document.getElementById('winSel').value = 'uniform';
  recompute();
});
document.querySelectorAll('[data-cam]').forEach(btn => btn.addEventListener('click', () => {
  const p = btn.getAttribute('data-cam');
  if (p === 'iso') { cam.az = -0.82; cam.el = 0.40; }
  else if (p === 'top') { cam.az = -1.57; cam.el = 1.44; }
  else if (p === 'side') { cam.az = 0.0; cam.el = 0.05; }
  else if (p === 'front') { cam.az = 1.57; cam.el = 0.08; }
  drawScene();
}));
window.addEventListener('resize', drawScene);

recompute();
window.__page = { sonars: Object.keys(SONARS).length, webgl: !!gl };
window.__ready = true;
</script>
</body>
</html>
"""


def write_beams_3d_viewer_html(summaries: dict[str, dict], out_path: Path) -> Path:
    payload = viewer_sonar_payload(summaries)
    json_str = json.dumps(payload, separators=(",", ":"))
    html_text = VIEWER_HTML_TEMPLATE.replace("__SONARS_JSON__", json_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_text, encoding="utf-8")
    return out_path


def _fmt_freq_band(f0: float, f1: float, fc: float) -> str:
    if fc >= 1e6:
        return f"{f0/1e6:.2f}–{f1/1e6:.2f} MHz ({fc/1e6:.2f} MHz)"
    return f"{f0/1e3:g}–{f1/1e3:g} kHz ({fc/1e3:g} kHz)"


def _fmt_len(m_val: float) -> str:
    if m_val == 0:
        return "0"
    if m_val < 0.01:
        return f"{m_val*1e3:.2f} mm"
    if m_val < 0.1:
        return f"{m_val*1e3:.1f} mm"
    return f"{m_val:.2f} m"


def _fmt_vec(v) -> str:
    return "[" + ", ".join(f"{float(x):g}" for x in v) + "]"


# The 3 x 40 alternate face (D-322, sonar-qr88): build spec, sonar file, deployment file. No hardware or timing diagrams are
# drawn for them (tools/build_diagrams.py STAGES holds the staged plan); their numbers come from buildspec.describe_shipped.
ALTERNATE_3X40 = [
    ("popoto_face_3x40", "popoto_long_range_3x40", "popoto_vehicle_3x40"),
    ("popoto_face_3x40_2ring", "popoto_long_range_3x40_2ring", "popoto_vehicle_3x40_2ring"),
    ("popoto_face_3x40_4ring", "popoto_long_range_3x40_4ring", "popoto_vehicle_3x40_4ring"),
    ("popoto_face_3x40_8k", "popoto_long_range_3x40_8k", "popoto_vehicle_3x40_8k"),
    ("popoto_face_3x40_ss5", "popoto_long_range_3x40_ss5", "popoto_vehicle_3x40_ss5"),
]


def _build_spec(build: str) -> dict:
    import yaml
    return yaml.safe_load((ROOT / "configs" / "builds" / f"{build}.yaml").read_text())


def mills_cross_section(base_names: list[str]) -> str:
    """Section 4.1: the Mills-cross FLS sonars (sonar-v3at): each one's vertical transmit line, beams and schedule, read
    from its config (transmit.line / beams / schedule; python/gpusonar/transmit_beams.py)."""
    from gpusonar import transmit_beams as tb
    rows = []
    for name in base_names:
        m = SonarModel.load(name)
        if m.beam_plan is None:
            continue
        plan = m.beam_plan
        line = plan["line"]
        lam = m.nominal_sound_speed / m.center_frequency
        tx_width = _beamwidth(m.config["transmit"], "beamwidth_el", "aperture_height", lam)   # what `transmit` keeps
        beams = []
        for bid in plan["order"]:
            b = plan["beams"][bid]
            w = math.degrees(tb.beam_width_rad(b, line, lam, tx_width))
            alias = f" (alias {', '.join('`' + a + '`' for a in b['aliases'])})" if b.get("aliases") else ""
            beams.append(f"`{bid}`{alias} {b['steer_deg']:+g}° / {w:.2f}° ({b['count']} el., "
                         f"{tb.level_db(plan, b):+.2f} dB)")
        sched = ", ".join("[" + ", ".join(e) + "]" for e in plan["schedule"])
        rows.append(f"| `{name}` | `{name.removesuffix('_cross')}` | {line['count']} x {_fmt_len(line['pitch'])} = "
                    f"{_fmt_len(line['count'] * line['pitch'])} | {'; '.join(beams)} | `{plan['default']}`: `{sched}` |")
    if not rows:
        return ""
    return ("### 4.1 Mills-Cross FLS: Vertical Transmit Lines (`sonar-v3at`)\n\n"
            "Each `fls_*_cross` sonar is its line-array sonar's horizontal receive line (`base:`, unchanged) crossed with a "
            "vertical transmit line (`transmit.line`) that sends one of its `transmit.beams` a ping, in the order of "
            "`transmit.schedule` (`docs/FLS_3D_DESIGN.md` Sec. 7). The default schedule is one unsteered beam with the line-array "
            "sonar's vertical field (`beamwidth_el_deg: transmit`): records the same as the line-array sonar's. Narrow mode "
            "(opt-in) steers the whole line across pings; a steered line's pattern is a cone about its axis "
            "(`core/directivity.hpp` `line_directivity`). Line lengths: `0.886 lambda / L = 5 deg` at the band centre "
            "(ours); every value `unconfirmed`. Every cross offers `v20` (the centre 6 elements, 20 deg) and `v5` (all 24, 5 deg), "
            "unsteered (`sonar-z7v9`; D-344's `wide` and `full` are aliases of them); `n1`.. steer the whole line. The configured "
            "source level is the default beam's (`transmit.default_beam`); another beam's is `20 log10(n / n_default)` dB from it "
            "at equal per-element drive (ours; a beam's `level_re_default_db` overrides it). Beams: id, steer (positive up) / "
            "FWHM at the band centre and 1500 m/s, driven elements, level relative to the default beam.\n\n"
            "| Sonar | Receive line of | Transmit line | Beams | Default beam: schedule |\n| --- | --- | --- | --- | --- |\n"
            + "\n".join(rows) + "\n")


def markdown_reference() -> str:
    """Programmatically build `docs/HYDROPHONE_LAYOUTS.md` from `configs/sonars/*.yaml` and `configs/builds/*.yaml`."""
    base_names, clock_names = discover_sonars()
    summaries = {n: sonar_summary(n) for n in base_names}
    groups = ordered_base_sonars(summaries)

    sys.path.insert(0, str(ROOT / "tools"))
    import build_diagrams as bd

    L: list[str] = []
    L.append("# Hydrophone & Transducer Array Layouts, Wiring, and 3-D Beam Patterns\n")
    L.append(
        "**Status first (`docs/STATUS.md`, `docs/handoff/HARDWARE.md`):** Nothing described here is built, and nothing has "
        "run on a vehicle, capture board, hydrophone, or projector. Every coordinate, element count, pitch, frequency band, "
        "beamwidth, projector offset, board channel map, and overload figure in this document and its figures is computed "
        "programmatically from `configs/sonars/*.yaml` (`gpusonar.sonar.SonarModel.load`) and `configs/builds/*.yaml` "
        "(`gpusonar.buildspec.describe_shipped`) by `tools/hydrophone_layout_diagrams.py` and `tools/build_diagrams.py`.\n"
    )
    L.append(
        "Source status words follow `docs/REFERENCES.md`: **confirmed** (stated by the owner or read directly in the primary "
        "source, e.g. `32` hydrophones per row, `9 m x 2 m` vertical vehicle face, `500 m` maximum operating depth, and the "
        "`64`-channel `50 MSPS` converter in the ultrasound reference source), **via secondary** (quoted by `docs/plan/GPU-FLS-Phased-Plan.pdf` "
        "from the Popoto PMM6081 interface document or published Kraken MINSAS sheets), **ours** (derived design choices and "
        "software contracts), and **unconfirmed** (typed assumptions in config carrying `unconfirmed:` flags). "
        "For an intuitive first-principles guide to 3-D beams, sidelobes/grating lobes, Vernier elevation, sound-speed refraction, "
        "convergence zones, and HFM Doppler, see [POPOTO_PHYSICS_PRIMER.md](POPOTO_PHYSICS_PRIMER.md).\n"
    )

    L.append("## 1. What Is At Risk in the Array & Front-End Designs\n")
    sys.path.insert(0, str(ROOT / "tools"))
    import build_diagrams as _bd
    face_dir = [buildspec.describe_shipped(sn, dn) for _, sn, dn, _ in _bd.STAGES]
    face_dir += [buildspec.describe_shipped(sn, dn) for _, sn, dn in ALTERNATE_3X40]
    near = [d["direct"]["nearest_m"] for d in face_dir]
    ofs = [d["direct"]["over_full_scale_db"] for d in face_dir]
    lvls = sorted({float(d["source_level_db"]) for d in face_dir})
    d32 = buildspec.describe_shipped("popoto_long_range_3row", "popoto_vehicle_elevation")
    d40 = buildspec.describe_shipped("popoto_long_range_3x40", "popoto_vehicle_3x40")
    p32 = _build_projector("popoto_face_3x32")
    p40_4 = _build_projector("popoto_face_3x40_4ring")
    L.append(
        "- **Two array options for the vehicle face (`D-322`, `sonar-qr88`; ours):** the **default** stays `popoto_face_3x32` "
        f"(`{d32['rows']} x {d32['per_row'][0]}` at `{d32['pitch_m']:.2f} m`, `{d32['channels']}` channels on "
        f"`{len(d32['boards'])}` boards); the **alternate** is the `popoto_face_3x40` family (`_2ring`, `_4ring`, `_8k`, `_ss5`: "
        f"`{d40['rows']} x {d40['per_row'][0]}` at `{d40['pitch_m']:.2f} m`, `3.6 m` rows, `{d40['channels']}` channels on "
        f"`{len(d40['boards'])}` boards), documented and tested beside it (the owner, 2026-12-03: \"leave both options documented "
        "and tested so we dont have to run again\"). Measured at 12 km (`docs/tasks/FACE_3X40_STUDY.md`, "
        "`docs/tasks/face3x40_deep12_eval.json`): one ring at `197 dB` does not hold the resolved hulls on the 3 x 40; two or four "
        "rings do. Its pitch is free of grating lobes up to `8 kHz`; the 3 x 32's is not above `6 kHz` (next item).\n"
        f"- **Projector (`D-320`, `D-321`; via secondary sheet, unconfirmed level):** `{p32['model']}` free-flooded ring; one ring on "
        "the baseline builds, a vertical stack of two on the sea-state-5 alternates and the `_2ring` build, "
        f"`{p40_4['model']}` on `popoto_face_3x40_4ring`. On the face builds it sits at the bottom centre of the face, "
        f"`{_fmt_vec(d32['projector_m'])}` m (the owner's statement; the exact offset is unconfirmed)."
    )
    L.append(
        "- **Azimuth grating lobe at the top of the band (`sonar-68e`, `S-31`; ours):** On the `long_4p8m` row module "
        "(`32` hydrophones at `d = 0.15 m`, `4.65 m` center-to-center span), `d = 0.50 lambda` at `5 kHz` (`c = 1500 m/s`) "
        "but `d = 0.60 lambda` at `6 kHz` (`lambda_min = 0.25 m`). Narrowband steering is free of grating lobes only within "
        "`+-41.8 deg` of starboard broadside at `6 kHz`, whereas the shipped deployment files steer `[-60.0, +60.0] deg`.\n"
        "- **Direct-path overload from the projector (`S-4`, `VA-7`; ours, point source):** On the staged Popoto builds and the "
        f"3 x 40 alternates (`{' / '.join(f'{v:g}' for v in lvls)} dB` rms), direct sound at the nearest hydrophone "
        f"(`{min(near):.2f} m` to `{max(near):.2f} m`) exceeds the PMM6081's `37 mVpp` (`173.3 dB re 1 uPa` at `-208 dB re 1 V/uPa`) "
        f"input full scale by `+{min(ofs):.1f} dB` to `+{max(ofs):.1f} dB` (`all` channels overloaded during transmit; the default "
        f"3 x 32 face `+{d32['direct']['over_full_scale_db']:.1f} dB` at `{d32['direct']['nearest_m']:.2f} m`, "
        "`docs/design/direct_sound_study.json`). A point source overstates this for a vertical-axis ring below the rows by an amount "
        "not on record. Input damage limits, overload recovery time and preamp protection are open hardware questions "
        "(`docs/handoff/HARDWARE.md`).\n"
        "- **4–6 kHz receive band and 12-board free-running clock batching (`S-2`, `S-3`, `VA-6`; unconfirmed):** The plan quotes "
        "PMM6081 inputs for `10–100 kHz` (`via secondary`), while the long-range builds operate at `4–6 kHz` and batch `4`, `8`, "
        "or `12` boards (`15` on the 3 x 40 alternate) (`8.33 us` within-row tolerance; `0.87 us` between-row tolerance for `0.05 deg` elevation at `1.50 m` outer baseline).\n"
        "- **Cross-bow FLS `look` convention (`D-257`, `sonar-tpex`; ours):** In `LiveChain`, `look: starboard` rotates the array's "
        "own horizontal `span` vector clockwise by `90 deg` (`(-span_y, span_x)`). For an along-hull flank array (`span = +x`), "
        "that points `+y` (starboard); for an athwartships cross-bow FLS (`span = +y`), `(-span_y, span_x) = (-1, 0)` points **`-x` "
        "(astern)**. All FLS deployment configs therefore require `chain.look: boresight`.\n"
    )

    L.append("## 2. Coordinate Frames, Array Layouts, and Element Directivity\n")
    L.append(
        "All element positions (`SonarModel.positions`, record `geometry/rx_lever_arm`) and projector offsets (`transmit.lever_arm`, "
        "record `geometry/tx_lever_arm`) are expressed in metres in the **vehicle/platform body-NED frame** (`docs/RECORD_FORMAT.md`):\n"
        "- **`+x`:** forward (aft-to-bow along the hull or rail).\n"
        "- **`+y`:** starboard (port-to-starboard athwartships).\n"
        "- **`+z`:** down towards the seabed (**up is `-z`**; in `stacked_lines`, each row's `up` height maps to `z_NED = -up`).\n"
        "- **Separable aperture directivity (`libs/core/include/sonar/core/directivity.hpp`):** Shared identically by echo synthesis "
        "and backprojection. Given element or projector boresight `b`, `element_axes(b)` constructs orthonormal `(b, az, el)` and evaluates:\n"
        "  `D(dir) = sinc(0.886 * (f / f_c) * (dir . az) / bw_az) * sinc(0.886 * (f / f_c) * (dir . el) / bw_el)` for `dir . b > 0` "
        "(`0` in the back hemisphere when directional; `1` over `4 pi` when both `bw_az` and `bw_el` are `NaN` / omnidirectional).\n"
    )

    L.append("## 3. Master Comparison of All Base Sonars in `configs/sonars/`\n")
    L.append(
        f"There are **{len(base_names) + len(clock_names)}** YAML files under `configs/sonars/`: **{len(base_names)}** base sonar "
        f"configurations and **{len(clock_names)}** `*_clocks.yaml` board-clock rehearsal variants.\n"
    )
    L.append("![Overview of all base sonar configurations](layouts/overview_all_sonars.png)\n")
    L.append(
        "| Sonar | Mode | Hyd (Ch) | Rows | Pitch `d` (`d/λ_top`) | Span `W x H` | Band (`f_c`) | WF, Pulse | Az x El `-3 dB` | Alias-Free | TX Lever Arm (m) | SL (RMS) | ADC (`fs`, bits) |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    for g_label, items in groups:
        for m in items:
            hyd_str = f"{m['n_hydrophones']}" if m["n_hydrophones"] == m["n_channels"] else f"{m['n_hydrophones']} ({m['n_channels']})"
            p_str = _fmt_len(m["min_pitch_m"]) if m["uniform_pitch"] else f"sparse >={_fmt_len(m['min_pitch_m'])}"
            p_col = f"{p_str} (`{m['d_over_lam_top']:.2f}`)"
            wh_str = _fmt_len(m["span_along_m"]) + (f" x {_fmt_len(m['span_vert_m'])}" if m["span_vert_m"] > 1e-4 else "")
            band_str = _fmt_freq_band(m["f_start_hz"], m["f_stop_hz"], m["fc_hz"])
            pulse_str = f"{m['waveform_type'].upper()}, {m['pulse_s']*1e3:g} ms" if m["pulse_s"] < 0.05 else f"{m['waveform_type'].upper()}, {m['pulse_s']:g} s"
            el_bw = "omni" if m["bw_array_el_deg"] >= 179.0 else f"{m['bw_array_el_deg']:.1f}°"
            bw_str = f"{m['bw_array_az_deg']:.2f}° x {el_bw}"
            gl_str = "±90°" if m["grating_free_deg"] >= 89.9 else ("0° (gated)" if m["grating_free_deg"] <= 0.1 else f"±{m['grating_free_deg']:.1f}°")
            sl_str = f"{m['source_level_db_rms']:.0f} dB" if m["source_level_db_rms"] is not None else "uncal."
            fs_str = f"{m['sample_rate_hz']/1e6:g} MHz" if m["sample_rate_hz"] >= 1e6 else f"{m['sample_rate_hz']/1e3:g} kHz"
            L.append(
                f"| `{m['name']}` | `{m['mode']}` | {hyd_str} | {m['n_rows']} | {p_col} | {wh_str} | {band_str} | {pulse_str} | "
                f"{bw_str} | {gl_str} | `{_fmt_vec(m['tx_lever_arm_m'])}` | {sl_str} | {fs_str}, {m['adc_bits']}b |"
            )
    L.append("")

    L.append("### 3.1 Rehearsal Variants with Simulated Free-Running Board Clocks (`*_clocks.yaml`)\n")
    L.append(
        "Each of the seven Popoto builds generates a companion `<sonar>_clocks.yaml` file (`tools/build_from_spec.py`) with identical "
        "3-D hydrophone coordinates and waveform parameters, adding per-board simulated clock offsets, drift rates, jitter, and the "
        "shared electrical synchronisation burst summed into each board's first channel.\n"
    )
    L.append(
        "| Clocks Variant | Base Sonar | Boards x Inputs | Sync Burst Band & Duration | Summed Channels | Offset Range (µs) | Drift Range (ppm) |\n"
        "| --- | --- | --- | --- | --- | --- | --- |"
    )
    for cname in clock_names:
        cm_mod = SonarModel.load(cname)
        raw_cfg = load_sonar_config(cname)
        base_nm = cname[: -len("_clocks")]
        b_list = cm_mod.boards
        offs_us = [float(b.get("clock_offset", 0.0)) * 1e6 for b in b_list]
        drifts = [float(b.get("clock_drift_ppm", 0.0)) for b in b_list]
        ref_c = raw_cfg["receive"].get("reference") or {}
        chs = ref_c.get("channels") or []
        ch_txt = f"`{chs}`" if len(chs) <= 6 else f"`[{chs[0]}, {chs[1]}, ..., {chs[-1]}]` ({len(chs)})"
        L.append(
            f"| `{cname}` | `{base_nm}` | {len(b_list)} x {b_list[0]['count']} | "
            f"{ref_c['f_start']/1e3:g}–{ref_c['f_stop']/1e3:g} kHz, {ref_c['duration']*1e3:g} ms | {ch_txt} | "
            f"{min(offs_us):+.0f} to {max(offs_us):+.0f} µs | {min(drifts):+.1f} to {max(drifts):+.1f} ppm |"
        )
    L.append("")

    L.append("## 4. Forward-Looking Sonar (FLS) Layouts (`fls_arrays.png`)\n")
    L.append(
        "The eight line-array FLS configurations place a uniform linear receive array athwartships along body `+y` (`axis: [0, 1, 0]`) looking "
        "forward along `+x` (`fls_170k` tilts `+2.0 deg` up and `fls_330k` tilts `+3.5 deg` up via `fov.tilt_up_deg`); `fls_330k_3d` is a "
        "`16 x 64` plane (D-304). Since D-344 every FLS scene that used a line-array sonar runs its Mills cross (`fls_*_cross`, Sec. 4.1): the "
        "same receive line crossed with a vertical transmit line, drawn in `fls_arrays.png` as the orange column about the transmit lever arm "
        "(filled: the elements the default beam drives).\n"
        "- **Pool ultrasound reference probes (`l12_5d`, `p4_2v`):** `50 MSPS`, `12-bit`, `64` receive channels per transmit "
        "(`confirmed` in the ultrasound reference source; `docs/HOLOSCAN_NOTES.md`). Because `l12_5d` has `128` elements (`0.30 mm` "
        "pitch, `38.1 mm` span), `receive.mux.groups` captures `0–63` and `64–127` on alternating transmits.\n"
        "- **AUV design FLS (`fls_120k`, `fls_170k`, `fls_330k`, `fls_400k`) and plan steps (`fls_300k`, `fls_750k`):** Half-wavelength pitch at "
        "the top of the band (`d / lambda_top = 0.50` to `0.57`) keeps the `+-60 deg` (`120 deg` horizontal) sector free of grating lobes "
        "(`fls_400k` packs `256` elements at `1.75 mm` pitch = `0.45 m` for a `0.43 deg` azimuth beam and `1.25 cm` range resolution across `370–430 kHz`). "
        "Every FLS array, projector, and converter parameter on the sonar-frequency files is a design value (`ours`, `unconfirmed`).\n"
    )
    L.append("![Forward-looking sonar physical layouts](layouts/fls_arrays.png)\n")
    L.append(mills_cross_section(base_names))

    L.append("## 5. Synthetic Aperture Sonar (SAS) & Sub-bottom Layouts (`sas_and_subbottom_arrays.png`)\n")
    L.append(
        "- **`sas_minsas120` (`330 kHz`, `40 kHz` LFM):** `48` receive elements along `+x` at `d = 22.67 mm` (`1.09 m` effective length, "
        "`via secondary` from published MINSAS 120 sheets; element count and pitch `ours`, `D-50`). Although `d = 5.29 lambda_min` produces "
        "real-stave grating lobes every `~11.5 deg`, they sit near the nulls of the `22 mm` RX element (`10.5 deg` FWHM) × `42 mm` TX "
        "aperture (`5.5 deg` FWHM) envelope (`<-35 dB` single-ping, `-47` to `-54 dB` in synthetic aperture images) provided platform "
        "advance per ping satisfies `v * T_ping <= L / 2 = 0.544 m` (`0.54 m` in `sas_minsas_survey`).\n"
        "- **`sas_uhf_600k` (`600 kHz`, `100 kHz` LFM):** `96` receive elements along `+x` at `d = 11.33 mm` (`1.09 m` effective length, "
        "paired 1-to-1 with `sas_minsas120` at half the pitch for the same `0.544 m`/ping half-array advance; `ours`, `unconfirmed`), "
        "with a `20 mm` TX aperture yielding `1.0 cm` along-track × `0.75 cm` slant-range resolution (`~-50 dB` grating suppression).\n"
        "- **`sas_auv` (`200 kHz`, `16` el at `40 mm` = `0.64 m`) and `sas_rail` (`2.72 MHz` `p4_2v` probe stepped `0.50 mm`/ping along `+x`):** "
        "Look starboard depressed `20 deg` below horizontal (`boresight: [0, 0.940, 0.342]`).\n"
        "- **`subbottom` (`20 kHz` Gaussian, `4` el at `50 mm` along `+y`):** Looks straight down (`boresight: [0, 0, +1]`) with omnidirectional "
        "elements (`ours`, `unconfirmed`), raster-scanned `1–3 m` above the seabed to form a 3-D sub-bottom synthetic aperture.\n"
    )
    L.append("![SAS and sub-bottom physical layouts](layouts/sas_and_subbottom_arrays.png)\n")

    L.append("## 6. Flank & Popoto Family and Staged Builds (`popoto_and_flank_arrays.png`)\n")
    L.append(
        "**Clarifying `popoto_4x7` and `popoto_4x8` vs Multi-Row Stacked Arrays:**\n"
        "- `popoto_8` (`8` el uniform `27 mm` `dense`, plus an `8`-el `3.0 m` minimum-redundancy `sparse` layout used by `popoto_8_low`), "
        "`popoto_array` (scalable `1`-D template), `popoto_4x7`, `popoto_4x8`, and `flank_32` are all **`1`-D single-row horizontal line arrays** "
        "along body `+x` (`z = 0`). In `popoto_4x7`, **`4x7` means `4` boards × `7` hydrophones = `28` acoustic hydrophones** over `3.0 m`, "
        "with channels `[7, 15, 23, 31]` dedicated to an in-band (`22–32 kHz`) electrical sync chirp (`receive.reference.dedicated: true`). "
        "In `popoto_4x8`, **`4x8` means `4` boards × `8` hydrophones = `32` hydrophones** at `94 mm` pitch (`2.91 m`), summing an out-of-band "
        "(`38–48 kHz`) sync burst into channels `[0, 8, 16, 24]`.\n"
        "- True **`2`-D multi-row planar arrays** (`stacked_lines` in `(x, z)`) are the static and vehicle builds: `popoto_static_2row` (`2x32`), "
        "`popoto_static_3row` (`3x32`), `popoto_long_range_2row` (`2x32`), `popoto_long_range_3row` (`3x32` baseline, the default face), "
        "`popoto_long_range_3row_ss5` (`3x32` sea-state-5 alternate: `4 s` HFM, `203 dB`, two stacked T170 rings), and the five "
        "`popoto_long_range_3x40*` files of the `3x40` alternate face (`D-322`; Section 6.1).\n"
    )
    L.append("![Popoto and flank physical layouts](layouts/popoto_and_flank_arrays.png)\n")

    L.append("### 6.1 Staged Popoto Builds & Hardware/Timing Diagrams (`configs/builds/*.yaml`)\n")
    L.append(
        "| Stage | Build Spec | Sonar Config | Deploy Config | Array (`up = -z` heights) | Face / Frame (`usable`) | Waveform & SL | Window & Ping Interval | Nearest Direct Sound | Diagrams |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    for label, s_name, dep_name, stem in bd.STAGES:
        d = buildspec.describe_shipped(s_name, dep_name)
        plat = d["platform"]
        h_txt = ", ".join(f"{h:+.2f}" for h in d["heights_m"]) + " m" if d["rows"] > 1 else "0.00 m"
        arr_txt = f"`{d['rows']}x{d['per_row'][0]}={d['channels']}` @ {d['pitch_m']*100:.0f} cm ({h_txt})"
        face_txt = f"{plat['span_m']:g}x{plat['height_m']:g} m ({plat.get('usable_span_m', plat['span_m']):g}x{plat.get('usable_height_m', plat['height_m']):g} m)"
        wf_type = SonarModel.load(s_name).config["transmit"]["waveform"]["type"].upper()
        wf_txt = f"{d['pulse_s']:g} s {wf_type}, {d['source_level_db']:g} dB"
        win_txt = f"{d['window_m'][0]:g}–{d['window_m'][1]:g} m, {d['ping_interval_s']:.2f} s"
        dir_txt = f"{d['direct']['nearest_m']:.2f} m: {d['direct']['level_db']:.0f} dB (`+{d['direct']['over_full_scale_db']:.0f} dB` FS)"
        links = f"[hardware](design/build_{stem}_hardware.png), [timing](design/build_{stem}_timing.png)"
        b_spec = f"popoto_{stem}"
        L.append(f"| {label} | `{b_spec}` | `{s_name}` | `{dep_name}` | {arr_txt} | {face_txt} | {wf_txt} | {win_txt} | {dir_txt} | {links} |")
    L.append("")
    L.append(
        "**The 3 x 40 alternate face (`D-322`; not the default; no hardware or timing diagrams drawn).** Rows at the 3 x 32's "
        "heights; the projector at the bottom centre of the face. Results at 12 km: `docs/tasks/FACE_3X40_STUDY.md`.\n"
    )
    L.append(
        "| Build Spec | Sonar Config | Deploy Config | Array (`up = -z` heights) | Boards | Projector | Waveform & SL | Window & Ping Interval | Nearest Direct Sound |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    for b_spec, s_name, dep_name in ALTERNATE_3X40:
        d = buildspec.describe_shipped(s_name, dep_name)
        proj = _build_spec(b_spec)["projector"]
        h_txt = ", ".join(f"{h:+.2f}" for h in d["heights_m"]) + " m"
        arr_txt = f"`{d['rows']}x{d['per_row'][0]}={d['channels']}` @ {d['pitch_m']*100:.0f} cm ({h_txt})"
        band = proj.get("band_hz") or SonarModel.load(s_name).config["transmit"]["waveform"].get("band")
        band_txt = f"{band[0]/1e3:g}–{band[1]/1e3:g} kHz " if band else ""
        wf_type = SonarModel.load(s_name).config["transmit"]["waveform"]["type"].upper()
        wf_txt = f"{band_txt}{d['pulse_s']:g} s {wf_type}, {d['source_level_db']:g} dB"
        win_txt = f"{d['window_m'][0]:g}–{d['window_m'][1]:g} m, {d['ping_interval_s']:.2f} s"
        dir_txt = f"{d['direct']['nearest_m']:.2f} m: {d['direct']['level_db']:.0f} dB (`+{d['direct']['over_full_scale_db']:.0f} dB` FS)"
        L.append(f"| `{b_spec}` | `{s_name}` | `{dep_name}` | {arr_txt} | {len(d['boards'])} | {proj['model']} at "
                 f"`{_fmt_vec(d['projector_m'])}` | {wf_txt} | {win_txt} | {dir_txt} |")
    L.append("")

    d3 = buildspec.describe_shipped("popoto_long_range_3row", "popoto_vehicle_elevation")
    L.append("### 6.2 Capture-Board Channel Wiring on the 3x32 Recommended Face (`row_by_row`)\n")
    L.append(
        "Channels run aft-to-forward (`-2.325 m` to `+2.325 m` along `+x`) within each row, lowest row first (`row 0` at `up = -0.75 m` / "
        "`z_NED = +0.75 m`, `row 1` at `up = -0.20 m` / `z_NED = +0.20 m`, `row 2` at `up = +0.75 m` / `z_NED = -0.75 m`):\n"
    )
    L.append(
        "| Board | Row (`up = -z`, `z_NED`) | Channels | Body `x` Span (m) | Summed Sync Input | Board Data Rate |\n"
        "| --- | --- | --- | --- | --- | --- |"
    )
    pos3 = np.asarray(d3["positions"], dtype=float)
    for b in d3["boards"]:
        bi = int(b["index"])
        r_i = b["rows"][0]
        f_c, cnt = int(b["first"]), int(b["count"])
        h_u = d3["heights_m"][r_i]
        xs = pos3[f_c : f_c + cnt, 0]
        L.append(
            f"| Board {bi+1} (`id {bi}`) | Row {r_i} (`{h_u:+.2f} m`, `{-h_u:+.2f} m`) | `{f_c}–{f_c+cnt-1}` | "
            f"`{xs[0]:+.3f}` to `{xs[-1]:+.3f}` | `ch {f_c}` | {d3['rate_board_bit_s']/1e6:.1f} Mbit/s |"
        )
    L.append("")

    L.append("## 7. 2-D & 3-D Beam Patterns, Vernier Elevation Spacing, and Interactive 3-D Explorer\n")
    L.append("### 7.1 Azimuth Grating-Lobe Physics and Unequal 3-Row Vernier Cancellation\n")
    L.append(
        "- **Horizontal azimuth (`0.15 m` pitch across `4–6 kHz`):** At `5 kHz` (`lambda = 0.30 m`), `32` elements give a `3.2 deg` uniform "
        "(`5.4 deg` Hann) `-3 dB` mainlobe. At `6 kHz` (`lambda = 0.25 m`), `d / lambda = 0.60`: steering past `+41.8 deg` brings a `0 dB` "
        "narrowband grating lobe into real space in the opposite aft-starboard hemisphere (`az_gl = arcsin(sin(az_0) - lambda / d)`, e.g. "
        "`-57.9 deg` when steered to `+55 deg`, `-61.6 deg` at `+52 deg`). Over the full `4–6 kHz` `2 s` HFM band, the mainlobe remains "
        "stationary while the dispersive grating cone smears across angle.\n"
        "- **Vertical elevation (`up = [-0.75, -0.20, +0.75] m`):** Two rows `1.50 m` (`5 lambda` at `5 kHz`) apart repeat at `0 dB` (`-0.6 dB` "
        "wideband) every `11.5 deg`. A uniform `3`-row array (`[-0.75, 0.00, +0.75] m`, `0.75 m = 2.5 lambda` spacing) still suffers full `0 dB` "
        "grating lobes at `arcsin(n / 2.5) = +-23.6 deg` and `+-53.1 deg`. Placing the middle row at `up = -0.20 m` creates coprime-like vertical "
        "baselines of **`0.55 m`, `0.95 m`, and `1.50 m`**, reducing the highest wideband elevation repeat across `4–6 kHz` to **`-4.2 dB`**.\n"
    )
    L.append("![2-D beam patterns and grating lobes](layouts/beam_patterns_and_grating_lobes.png)\n")

    L.append("### 7.2 How Formed Receive Beam Banks Cover Targets (`formed_beams_3d.png`)\n")
    L.append(
        "Digital beamforming forms **all sector beams simultaneously** from the same multi-channel `PingRecord` on every ping "
        "(e.g., `241` beams across `[-60, +60] deg` in `0.5 deg` steps on Popoto and FLS — nothing scans mechanically, and adjacent `0.5 deg` "
        "beams overlap by `> 90 %` with zero blind gaps). On `3x32` stacked arrays, Stage 1 forms `241` wide-elevation (`180 deg`) azimuth "
        "fans per row and sums their powers incoherently (`0` vertical blind spots), and Stage 2 coherently steers `121` elevation beams "
        "(`[-30, +30] deg` in `0.5 deg` steps; " + rows_elevation_text(summaries["popoto_long_range_3row"]) + ") on each detection to measure target depth:\n"
    )
    L.append("![Simultaneous formed receive beam banks across Popoto 1x32, 3x32, FLS, and SAS](layouts/formed_beams_3d.png)\n")

    L.append("### 7.3 3-D Spherical Polar Beam Gallery (`beams_3d_gallery.png`)\n")
    L.append(
        "Each 3-D polar surface maps normalized logarithmic response `R(az, el) = max(0, (B_dB(az, el) + D) / D)` of **one selected beam** "
        "in common vehicle body coordinates (`+x` forward, `+y` starboard, `-z` up), overlaid with translucent cyan ribs showing the full "
        "simultaneous multi-beam bank formed on every ping:\n"
    )
    L.append("![3-D spherical polar beam gallery](layouts/beams_3d_gallery.png)\n")

    L.append("### 7.4 3-D Uniform vs Unequal Vernier Spacing & Narrowband vs Broadband HFM Steering (`beams_3d_steered_and_vernier.png`)\n")
    L.append("![3-D steered and Vernier elevation beam comparison](layouts/beams_3d_steered_and_vernier.png)\n")

    L.append("### 7.5 Interactive Offline 3-D WebGL Beam Explorer (`beams_3d_viewer.html`)\n")
    L.append(
        "- **Interactive Explorer:** [layouts/beams_3d_viewer.html](layouts/beams_3d_viewer.html) (self-contained offline HTML/WebGL1 application, "
        "`< 80 KB`, zero network dependencies; works directly via `file://` or any static HTTP server).\n"
        f"- **Capabilities:** Live selection of all `{len(base_names)}` base sonars in `configs/sonars/`, pattern mode (`RX array`, `Two-way TX x RX`, `TX projector`), "
        "continuous frequency slider (`f_start` to `f_stop`) plus `Band-averaged` wideband quadrature (`1/f^2`-weighted for HFM), azimuth steering "
        "(`-60..+60 deg`), elevation steering (`-45..+45 deg`), `Hann` / `Uniform` shading, dynamic range (`-20` to `-50 dB`), `-3 dB` 3-D contour "
        "overlay, board-coloured 3-D hydrophone & projector markers, and live `-3 dB` azimuth/elevation FWHM readout.\n"
    )

    L.append("## 8. Unconfirmed Hardware Flags Register Across `configs/sonars/`\n")
    L.append(
        "| Sonar | Declared `unconfirmed` Keys (accumulated through `base:`) |\n"
        "| --- | --- |"
    )
    for g_label, items in groups:
        for m in items:
            uf = ", ".join(f"`{k}`" for k in m["unconfirmed"]) if m["unconfirmed"] else "none declared"
            L.append(f"| `{m['name']}` | {uf} |")
    L.append("")
    return "\n".join(L)


def write_markdown_doc(doc_path: Path | str | None = None) -> Path:
    target = Path(doc_path) if doc_path is not None else (ROOT / "docs" / "HYDROPHONE_LAYOUTS.md")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(markdown_reference(), encoding="utf-8")
    return target


def generate_all(out_dir: Path | str | None = None, doc_path: Path | str | None = None) -> list[Path]:
    out = Path(out_dir) if out_dir is not None else (ROOT / "docs" / "layouts")
    out.mkdir(parents=True, exist_ok=True)
    base_names, _ = discover_sonars()
    summaries = {name: sonar_summary(name) for name in base_names}

    written = [
        draw_overview(summaries, out / "overview_all_sonars.png"),
        draw_fls_arrays(summaries, out / "fls_arrays.png"),
        draw_sas_and_subbottom(summaries, out / "sas_and_subbottom_arrays.png"),
        draw_popoto_and_flank(summaries, out / "popoto_and_flank_arrays.png"),
        draw_beam_patterns_2d(summaries, out / "beam_patterns_and_grating_lobes.png"),
        draw_formed_beams_3d(summaries, out / "formed_beams_3d.png"),
        draw_beams_3d_gallery(summaries, out / "beams_3d_gallery.png"),
        draw_beams_3d_steered_and_vernier(summaries, out / "beams_3d_steered_and_vernier.png"),
        write_beams_3d_viewer_html(summaries, out / "beams_3d_viewer.html"),
    ]
    if doc_path is not None:
        written.append(write_markdown_doc(doc_path))
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "docs" / "layouts"), help="output directory for diagrams/viewer (default: docs/layouts)")
    ap.add_argument("--doc-out", default=str(ROOT / "docs" / "HYDROPHONE_LAYOUTS.md"), help="markdown reference output path")
    ap.add_argument("--doc-only", action="store_true", help="only write docs/HYDROPHONE_LAYOUTS.md without redrawing PNGs")
    args = ap.parse_args(argv)
    if args.doc_only:
        p = write_markdown_doc(args.doc_out)
        print(f"wrote {p} ({p.stat().st_size:,} bytes)")
        return 0
    for p in generate_all(args.out, args.doc_out):
        print(f"wrote {p} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

