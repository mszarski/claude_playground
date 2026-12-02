#!/usr/bin/env python3
"""Educational underwater acoustics & array-design diagrams for `docs/POPOTO_PHYSICS_PRIMER.md`.

Generates six multi-panel figures under `docs/primer/` (or `--out-dir DIR`) grounded in the
Popoto `4-6 kHz` long-range flank array (`configs/builds/popoto_face_3x32.yaml`,
`configs/sonars/popoto_long_range_3row.yaml`) and `gpusonar`'s acoustic, ray-tracing,
beamforming, and surface-bubble models:

  01_sound_scales_and_beamforming.png      ping timeline, blind zone, pulse compression & digital delay-and-sum
  02_lobes_shading_and_grating.png         sidelobe shading, port/starboard mirror & 4-6 kHz grating-lobe cones
  03_3d_beams_and_vernier_depth.png        1x32 vs 3x32 3-D volumetric beams, unequal Vernier rows & Lloyd's mirror
  04_sound_velocity_and_refraction.png     c(z) physics, Snell refraction, summer shadow zone & 12 km depth bias
  05_convergence_zones_and_ocean_regimes.png  deep-ocean SOFAR/CZ ray fan (depth excess vs 2500 m bed) & 5 kHz vs 1 kHz TL
  06_non_obvious_gotchas.png               noise vs reverb limit, LFM vs HFM Doppler, 100 m hull split & SS5 bubbles
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import gridspec  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge  # noqa: E402

from gpusonar import acoustics, raytrace  # noqa: E402
from gpusonar.sim import noise as sim_noise  # noqa: E402
from gpusonar.sim import surface as sim_surface  # noqa: E402
from gpusonar.sonar import SonarModel  # noqa: E402

BLUE = "#2563eb"
NAVY = "#1e3a8a"
ORANGE = "#ea580c"
AQUA = "#0d9488"
GREEN = "#15803d"
YELLOW = "#ca8a04"
VIOLET = "#7c3aed"
ROSE = "#be185d"
RED = "#dc2626"
SLATE = "#64748b"
INK = "#0f172a"
MUTED = "#475569"
SURFACE = "#fcfcfb"
PANEL_BG = "#f8fafc"
GRID = "#cbd5e1"

RC = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.size": 9.5,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "text.color": INK,
    "axes.edgecolor": "#94a3b8",
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "grid.alpha": 0.55,
    "grid.linewidth": 0.7,
}

BOX_WHITE = dict(boxstyle="round,pad=0.30", facecolor=SURFACE, edgecolor="#cbd5e1", alpha=0.95, lw=0.9)
BOX_WARN = dict(boxstyle="round,pad=0.30", facecolor="#fff7ed", edgecolor="#fdba74", alpha=0.96, lw=1.0)
BOX_INFO = dict(boxstyle="round,pad=0.30", facecolor="#eff6ff", edgecolor="#93c5fd", alpha=0.96, lw=1.0)
BOX_GOOD = dict(boxstyle="round,pad=0.30", facecolor="#f0fdf4", edgecolor="#86efac", alpha=0.96, lw=1.0)


# ---------------------------------------------------------------------------
# Reusable acoustic & array-physics helper functions (exercised by unit tests)
# ---------------------------------------------------------------------------


def popoto_shipped_params() -> dict:
    """Load exact shipped `popoto_long_range_3row` parameters from `configs/sonars/`."""
    m = SonarModel.load("popoto_long_range_3row")
    wf = m.config["transmit"]["waveform"]
    pos = m.positions.copy()
    row_up = sorted(np.unique(np.round(-pos[:, 2], 5)).tolist())
    x_row0 = np.sort(pos[np.abs(-pos[:, 2] - row_up[0]) < 1e-4, 0])
    pitch_m = float(np.median(np.diff(x_row0)))
    return {
        "n_per_row": int(len(x_row0)),
        "n_rows": int(len(row_up)),
        "pitch_m": pitch_m,
        "span_along_m": float(x_row0[-1] - x_row0[0]),
        "eff_len_m": float(len(x_row0) * pitch_m),
        "row_up_m": [float(v) for v in row_up],
        "row_rel_m": [float(v - row_up[0]) for v in row_up],
        "f_start_hz": float(wf["f_start"]),
        "f_stop_hz": float(wf["f_stop"]),
        "fc_hz": float(m.center_frequency),
        "bandwidth_hz": float(m.bandwidth),
        "pulse_s": float(wf["duration"]),
        "sound_speed_m_s": float(m.nominal_sound_speed),
        "source_level_db_rms": float(m.source_level_db_rms),
        "window_range_m": [float(v) for v in m.config["receive"]["window"]["range"]],
    }


def grating_free_limit_deg(freq_hz: float, pitch_m: float, sound_speed: float = 1500.0) -> float:
    """Maximum steering magnitude `|theta_0|` (deg from broadside) with no grating lobe in `[-90, +90] deg`."""
    lam = float(sound_speed) / float(freq_hz)
    ratio = lam / float(pitch_m)
    if ratio >= 2.0:
        return 90.0
    if ratio <= 1.0:
        return 0.0
    return float(math.degrees(math.asin(min(ratio - 1.0, 1.0))))


def grating_lobe_angles_deg(
    steer_deg: float, freq_hz: float, pitch_m: float, sound_speed: float = 1500.0
) -> list[float]:
    """All real-space grating-lobe angles `theta_m != steer_deg` in `[-90, +90] deg` for uniform pitch `pitch_m`."""
    s0 = math.sin(math.radians(float(steer_deg)))
    step = (float(sound_speed) / float(freq_hz)) / float(pitch_m)
    out: list[float] = []
    for m in range(-6, 7):
        if m == 0:
            continue
        sm = s0 + m * step
        if -1.0 <= sm <= 1.0:
            out.append(float(math.degrees(math.asin(sm))))
    return sorted(out)


def line_array_factor_db(
    angles_deg: np.ndarray,
    n_elements: int,
    pitch_m: float,
    freq_hz: float,
    steer_deg: float = 0.0,
    window: str = "uniform",
    sound_speed: float = 1500.0,
    floor_db: float = -50.0,
) -> np.ndarray:
    """1-D uniform linear array response in dB (normalized to 0 dB peak at `steer_deg`)."""
    ang = np.radians(np.asarray(angles_deg, dtype=float))
    s0 = math.sin(math.radians(float(steer_deg)))
    xs = (np.arange(int(n_elements), dtype=float) - 0.5 * (n_elements - 1)) * float(pitch_m)
    if window == "uniform":
        w = np.ones(n_elements, dtype=float)
    elif window == "hann":
        w = np.hanning(n_elements + 2)[1:-1]
    else:
        raise ValueError(f"unknown window {window!r}")
    w = w / np.sum(w)
    k = 2.0 * math.pi * float(freq_hz) / float(sound_speed)
    phase = k * np.outer(np.sin(ang) - s0, xs)
    amp = np.abs(np.exp(1j * phase) @ w)
    return np.maximum(20.0 * np.log10(np.maximum(amp, 1e-12)), floor_db)


def vertical_array_factor_db(
    el_deg: np.ndarray,
    row_heights_m: list[float] | np.ndarray,
    freqs_hz: np.ndarray | float,
    steer_el_deg: float = 0.0,
    sound_speed: float = 1500.0,
    hfm_weighted: bool = True,
    floor_db: float = -30.0,
) -> np.ndarray:
    """Elevation response (dB) of stacked horizontal rows at `row_heights_m` across `freqs_hz`."""
    el_rad = np.radians(np.asarray(el_deg, dtype=float))
    zs = np.asarray(row_heights_m, dtype=float)
    f_arr = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
    ds = np.sin(el_rad) - math.sin(math.radians(float(steer_el_deg)))

    if f_arr.size == 1 or not hfm_weighted:
        f_weights = np.ones_like(f_arr) / f_arr.size
    else:
        # Analytic HFM energy spectral density scales as 1 / f^2 across [f_start, f_stop]
        f_weights = (1.0 / (f_arr**2))
        f_weights = f_weights / np.sum(f_weights)

    power = np.zeros_like(el_rad, dtype=float)
    for f, wf in zip(f_arr, f_weights):
        k = 2.0 * math.pi * float(f) / float(sound_speed)
        resp = np.mean(np.exp(1j * k * np.outer(ds, zs)), axis=1)
        power += wf * (np.abs(resp) ** 2)
    return np.maximum(10.0 * np.log10(np.maximum(power, 1e-12)), floor_db)


def surface_bounce_delay_s(
    range_m: np.ndarray | float,
    z_own_m: float,
    z_target_m: float,
    sound_speed: float = 1500.0,
    two_way: bool = False,
) -> np.ndarray | float:
    """Exact isovelocity delay difference (s) between surface-reflected image path and direct path.

    One-way leg delay is `(R_surf - R_dir) / c ~ 2 * z_own * z_target / (c * R)`.
    If `two_way=True`, returns the round-trip difference between double-surface bounce and direct-direct
    (`2 * (R_surf - R_dir) / c ~ 4 * z_own * z_target / (c * R)`).
    """
    r = np.asarray(range_m, dtype=float)
    r_dir = np.hypot(r, float(z_target_m) - float(z_own_m))
    r_surf = np.hypot(r, float(z_target_m) + float(z_own_m))
    dt = (r_surf - r_dir) / float(sound_speed)
    if two_way:
        dt = 2.0 * dt
    return float(dt) if np.ndim(range_m) == 0 else dt


def lloyd_mirror_gain_db(
    range_m: np.ndarray,
    z_own_m: float,
    z_target_m: float,
    freq_hz: float = 5000.0,
    surface_refl: float = -1.0,
    sound_speed: float = 1500.0,
) -> np.ndarray:
    """One-way coherent interference factor `20 log10 |1 + mu * (R_dir/R_surf) * exp(-i 2 pi f dt)|` (dB re free-field)."""
    r = np.asarray(range_m, dtype=float)
    r_dir = np.hypot(r, float(z_target_m) - float(z_own_m))
    r_surf = np.hypot(r, float(z_target_m) + float(z_own_m))
    dt = (r_surf - r_dir) / float(sound_speed)
    field = 1.0 + float(surface_refl) * (r_dir / r_surf) * np.exp(-1j * 2.0 * math.pi * float(freq_hz) * dt)
    return 20.0 * np.log10(np.maximum(np.abs(field), 1e-6))


def deep_ocean_munk_profile(
    water_depth_m: float = 5000.0,
    z_axis_m: float = 1000.0,
    c_min: float = 1490.0,
    eps: float = 0.00737,
) -> raytrace.Profile:
    """Canonical Munk (1974) deep-ocean SOFAR sound-speed profile sampled as piecewise-linear knots.

    At `z = 0 m`, `c(0) ~ 1505.8 m/s` (or slightly warmer mixed top); minimum `1490.0 m/s` at `1000 m`;
    at `5000 m`, `c(5000) ~ 1545.5 m/s > c(0)` (positive depth excess -> refracted Convergence Zones).
    At `2500 m`, `c(2500) ~ 1506.9 m/s < c_surface_warm` when top is `1515 m/s` (zero depth excess -> bottom-limited).
    """
    zs = np.linspace(0.0, float(water_depth_m), 101)
    eta = 2.0 * (zs - float(z_axis_m)) / 1300.0
    cs = float(c_min) * (1.0 + float(eps) * (eta - 1.0 + np.exp(-eta)))
    # Add realistic temperate seasonal thermocline above 250 m so c(0) = 1515 m/s:
    # Then c_crit = 1515 m/s occurs at z ~ 3180 m!
    # Water deeper than ~3200 m (e.g. 5000 m) has depth excess -> Convergence Zones!
    # Water shallower than ~3200 m (e.g. 2500 m) lacks depth excess -> rays hit the bottom!
    thermocline_boost = 9.2 * np.exp(-zs / 140.0)
    cs = cs + thermocline_boost
    return raytrace.Profile(zs, cs, water_depth=float(water_depth_m))


def trace_ray_polyline(
    profile: raytrace.Profile, z0_m: float, launch_deg: float, r_max_m: float, n_samples: int = 500
) -> tuple[np.ndarray, np.ndarray, raytrace.Ray]:
    """Sample `(r_m, z_m)` smoothly along a `gpusonar.raytrace` ray together with its final `Ray` summary."""
    pts: list[tuple[float, float, float]] = [(0.0, float(z0_m), 0.0)]
    ang = math.radians(float(launch_deg))
    end_ray = raytrace.trace(profile, float(z0_m), ang, float(r_max_m), path=pts)
    pts.append((float(r_max_m), float(end_ray.z), float(end_ray.time)))
    # Also evaluate intermediate ranges so curved arcs plot smoothly inside thick layers
    rs_grid = np.linspace(0.0, float(r_max_m), int(n_samples))
    zs_grid = np.empty_like(rs_grid)
    zs_grid[0] = float(z0_m)
    for idx, r_val in enumerate(rs_grid[1:], start=1):
        zs_grid[idx] = raytrace.trace(profile, float(z0_m), ang, float(r_val)).z
    return rs_grid, zs_grid, end_ray


def find_first_convergence_zone_km(
    water_depth_m: float = 5000.0, z_source_m: float = 200.0, z_band_m: float = 350.0
) -> dict:
    """Measure refracted (zero-bottom-bounce) near-surface refocusing range in km on the deep Munk profile."""
    prof = deep_ocean_munk_profile(water_depth_m=water_depth_m)
    launch_degs = np.linspace(-10.5, -2.0, 35)
    cz1_ranges_km: list[float] = []
    bottom_hits = 0
    rs_km = np.linspace(25.0, 80.0, 221)
    for a_deg in launch_degs:
        ang = math.radians(float(a_deg))
        end80 = raytrace.trace(prof, z_source_m, ang, 80_000.0)
        if end80.n_bottom > 0:
            bottom_hits += 1
            continue
        zs = np.array([raytrace.trace(prof, z_source_m, ang, r * 1e3).z for r in rs_km])
        near = rs_km[zs <= float(z_band_m)]
        if near.size > 0:
            cz1_ranges_km.append(float(np.min(near)))
    return {
        "water_depth_m": float(water_depth_m),
        "c_surface_m_s": float(prof.c(0.0)),
        "c_bottom_m_s": float(prof.c(water_depth_m)),
        "depth_excess": bool(prof.c(water_depth_m) > prof.c(0.0)),
        "n_refracted_cz_rays": len(cz1_ranges_km),
        "n_bottom_hit_rays": int(bottom_hits),
        "cz1_range_km": float(np.median(cz1_ranges_km)) if cz1_ranges_km else None,
    }


def matched_filter_doppler_response(
    waveform_type: str,
    velocity_m_s: float,
    f_start_hz: float = 4000.0,
    f_stop_hz: float = 6000.0,
    duration_s: float = 2.0,
    fs_hz: float = 20000.0,
    sound_speed: float = 1500.0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute matched-filter envelope (dB re 0 m/s peak) vs range offset (m) under wideband time dilation.

    For closing radial speed `v > 0`, two-way time compression is `gamma = (1 + v/c) / (1 - v/c) ~ 1 + 2v/c`.
    Returns `(range_offset_m, env_db, peak_loss_db, peak_shift_m)`.
    """
    n_ref = int(round(duration_s * fs_hz))
    t_ref = np.arange(n_ref, dtype=float) / fs_hz
    bw = f_stop_hz - f_start_hz

    def synth_phase(tau: np.ndarray) -> np.ndarray:
        if waveform_type.lower() == "lfm":
            return 2.0 * math.pi * (f_start_hz * tau + 0.5 * (bw / duration_s) * (tau**2))
        if waveform_type.lower() == "hfm":
            k_hfm = (f_stop_hz - f_start_hz) / (duration_s * f_start_hz * f_stop_hz)
            return (-2.0 * math.pi / k_hfm) * np.log(np.maximum(1.0 - k_hfm * f_start_hz * tau, 1e-9))
        raise ValueError(f"unknown waveform_type {waveform_type!r}")

    win_ref = np.tukey(n_ref, alpha=0.1) if hasattr(np, "tukey") else np.ones(n_ref)
    if not hasattr(np, "tukey"):
        # Manual 10% Tukey taper
        edge = max(1, int(0.05 * n_ref))
        ramp = 0.5 * (1.0 - np.cos(math.pi * np.arange(edge) / edge))
        win_ref[:edge] = ramp
        win_ref[-edge:] = ramp[::-1]

    s_ref = win_ref * np.exp(1j * synth_phase(t_ref))
    norm0 = float(np.sum(np.abs(s_ref) ** 2))

    gamma = (1.0 + float(velocity_m_s) / float(sound_speed)) / (1.0 - float(velocity_m_s) / float(sound_speed))
    dur_rx = duration_s / gamma
    n_rx = int(round(dur_rx * fs_hz))
    t_rx = np.arange(n_rx, dtype=float) / fs_hz
    tau_scaled = gamma * t_rx
    win_rx = np.interp(tau_scaled, t_ref, win_ref, left=0.0, right=0.0)
    # Center the compressed/dilated pulse on the pulse midpoint so pure delay at midpoint = 0
    s_rx = win_rx * np.exp(1j * synth_phase(tau_scaled))

    n_fft = 1 << int(math.ceil(math.log2(n_ref + n_rx + 1)))
    corr = np.fft.ifft(np.fft.fft(s_rx, n_fft) * np.conj(np.fft.fft(s_ref, n_fft)))
    corr = np.fft.fftshift(corr)
    lags = np.arange(n_fft) - (n_fft // 2)
    # Compensate for pulse-duration change `(dur_rx - duration_s)/2` relative to pulse leading edge vs midpoint:
    # In `gpusonar`, transmit starts at t=0, so midpoint shift is 0.5 * (1/gamma - 1) * T plus chirp coupling!
    # Wait: let's measure lag relative to true leading-edge t=0 (standard FFT matched filter `corr[lag = 0]` when v=0):
    lag_zero_idx = n_fft // 2
    lags_s = (np.arange(n_fft) - lag_zero_idx) / fs_hz
    range_off_m = 0.5 * float(sound_speed) * lags_s
    env = np.abs(corr) / norm0

    keep = np.abs(range_off_m) <= 80.0
    r_sub = range_off_m[keep]
    env_sub = env[keep]
    peak_val = float(np.max(env_sub))
    peak_loss_db = float(-20.0 * math.log10(max(peak_val, 1e-9)))
    peak_shift_m = float(r_sub[int(np.argmax(env_sub))])
    env_db = np.maximum(20.0 * np.log10(np.maximum(env_sub, 1e-6)), -40.0)
    return r_sub, env_db, peak_loss_db, peak_shift_m


# ---------------------------------------------------------------------------
# Styling helpers
# ---------------------------------------------------------------------------


def _header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.035, 0.965, title, fontsize=14.5, fontweight="bold", color=INK, va="top")
    fig.text(0.035, 0.933, subtitle, fontsize=9.8, color=MUTED, va="top")
    line = plt.Line2D([0.035, 0.965], [0.912, 0.912], transform=fig.transFigure, color="#cbd5e1", lw=1.1)
    fig.add_artist(line)


def _style_ax(ax: plt.Axes, grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, linestyle="--", alpha=0.5)


def _save(fig: plt.Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 1: Acoustic Scales & How Digital Beamforming Steers Without Moving Parts
# ---------------------------------------------------------------------------


def draw_01_sound_scales_and_beamforming(out_path: Path) -> Path:
    p = popoto_shipped_params()
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(16.8, 10.4))
        _header(
            fig,
            "1. Sound Scales in Water & How Digital Beamforming Steers Without Moving Parts",
            f"Popoto 4–6 kHz baseline (`popoto_long_range_3row`): c = {p['sound_speed_m_s']:.0f} m/s, "
            f"lambda = 0.25–0.375 m (0.30 m @ 5 kHz), 2.0 s HFM pulse, B = 2 kHz -> dR = 0.375 m",
        )
        gs = gridspec.GridSpec(
            2, 2, figure=fig, left=0.055, right=0.965, bottom=0.065, top=0.875, hspace=0.38, wspace=0.26,
            height_ratios=[0.92, 1.15]
        )

        # ---- Panel A (top full width): Ping timeline, 1.5 km blind zone, 16 s round trip, pulse compression ----
        ax_a = fig.add_subplot(gs[0, :])
        ax_a.set_xlim(0.0, 19.5)
        ax_a.set_ylim(-0.15, 2.35)
        ax_a.set_yticks([])
        ax_a.spines["left"].set_visible(False)
        _style_ax(ax_a, grid=False)
        ax_a.set_xlabel("Time since ping start  t  (seconds)   [ bottom labels also show monostatic range  R = c * t / 2 ]")
        ax_a.set_title(
            "A. Anatomy of One 18.93 s Ping Cycle: Why a 2 s Pulse Blinds 0–1.5 km Yet Resolves Targets to 0.375 m",
            loc="left", pad=10,
        )

        # Timeline blocks at y = 1.15..1.75
        y0, bh = 1.12, 0.58
        ax_a.add_patch(Rectangle((0.0, y0), 2.0, bh, facecolor="#fee2e2", edgecolor=RED, lw=1.5))
        ax_a.text(1.0, y0 + 0.5 * bh, "TX ON\n2.0 s HFM\n(3000 m wave!)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=RED)

        ax_a.add_patch(Rectangle((2.0, y0), 14.93, bh, facecolor="#dbeafe", edgecolor=BLUE, lw=1.4))
        ax_a.text(
            9.2, y0 + 0.5 * bh,
            "RECEIVE WINDOW  (t = 2.00 s -> 16.93 s  |  Monostatic Range  R = 1.50 km -> 12.70 km)\n"
            "All 32 / 64 / 96 hydrophones digitize continuously at 102.4 kHz (24-bit)",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color=NAVY,
        )
        ax_a.add_patch(Rectangle((16.93, y0), 2.0, bh, facecolor="#f1f5f9", edgecolor=SLATE, lw=1.1, linestyle="--"))
        ax_a.text(17.93, y0 + 0.5 * bh, "2.0 s tail /\nprocessing", ha="center", va="center", fontsize=8.5, color=MUTED)

        # Echo arrival marker at 12 km -> t = 16.0 s
        ax_a.axvline(16.0, ymin=0.51, ymax=0.88, color=GREEN, lw=2.0, linestyle="-.")
        ax_a.text(15.85, 1.90, "12 km echo arrives\nat t = 2R/c = 16.0 s", ha="right", va="bottom", fontsize=8.8, fontweight="bold", color=GREEN, bbox=BOX_GOOD)

        # Secondary range markers below bar
        for r_km in (0.0, 1.5, 3.0, 6.0, 9.0, 12.0):
            t_mark = 2.0 * r_km * 1000.0 / 1500.0
            ax_a.plot([t_mark, t_mark], [1.04, 1.12], color=INK, lw=1.1)
            ax_a.text(t_mark, 0.97, f"R = {r_km:g} km", ha="center", va="top", fontsize=8.3, color=MUTED)

        # Blind zone explanation vs Pulse Compression inset callouts in lower half y = 0.0..0.82
        ax_a.text(
            0.15, 0.42,
            "Why is R < cT/2 = 1.5 km blind?\n"
            "Sound travels 1500 m/s, so a 2.0 s chirp spans 3000 m in water.\n"
            "Projector direct blast (+22 dB above ADC full scale!) saturates\n"
            "every hydrophone until t = 2.0 s (echoes from R = 1.5 km).\n"
            "(4.0 s Sea State 5 pulse doubles blind range to 3.0 km.)",
            ha="left", va="center", fontsize=8.5, bbox=BOX_WARN,
        )
        ax_a.text(
            7.45, 0.42,
            "How does a 3000 m long pulse achieve 0.375 m range resolution?\n"
            "Matched filtering correlates the echo with the known 4–6 kHz chirp:\n"
            "  * Energy integrates over all 2.0 s:  +10 log10(B * T) = +36.0 dB gain!\n"
            "  * Compressed peak width is set ONLY by bandwidth B = 2000 Hz:\n"
            "      dt = 1 / B = 0.5 ms   ==>   dR = c / (2 B) = 0.375 m  (8,000x sharper!)",
            ha="left", va="center", fontsize=8.5, bbox=BOX_INFO,
        )
        ax_a.annotate(
            "", xy=(7.35, 0.42), xytext=(6.45, 0.42),
            arrowprops=dict(arrowstyle="->", lw=1.8, color=BLUE),
        )

        # ---- Panel B (bottom left): Staggered channel arrivals -> Delay-and-Sum alignment ----
        ax_b = fig.add_subplot(gs[1, 0])
        _style_ax(ax_b)
        theta0_deg = 25.0
        c = p["sound_speed_m_s"]
        d_ship = p["pitch_m"]
        t_ms = np.linspace(-2.5, 4.5, 1400)
        t_s = t_ms * 1e-3
        # Compressed 4-6 kHz sinc wavelet + realistic per-channel noise
        rng = np.random.default_rng(42)
        shown_idx = [0, 7, 15, 23, 31]
        for plot_row, ch_i in enumerate(shown_idx):
            x_n = (ch_i - 15.5) * d_ship
            tau_n = x_n * math.sin(math.radians(theta0_deg)) / c
            dt = t_s - tau_n
            wavelet = np.sinc(2000.0 * dt) * np.cos(2.0 * math.pi * 5000.0 * dt)
            noisy = wavelet + 0.28 * rng.standard_normal(t_s.size)
            y_base = plot_row * 1.65
            ax_b.plot(t_ms, y_base + 0.55 * noisy, color=BLUE, lw=0.95, alpha=0.88)
            ax_b.plot([tau_n * 1e3], [y_base + 0.55], "o", color=ORANGE, ms=4.8)
            ax_b.text(-2.42, y_base + 0.38, f"ch {ch_i:2d} (x={x_n:+.2f} m)", fontsize=8.0, color=INK, bbox=dict(boxstyle="round,pad=0.12", fc=SURFACE, ec="none", alpha=0.85))

        # Delay line connecting arrival peaks
        taus_shown = [((ch_i - 15.5) * d_ship * math.sin(math.radians(theta0_deg)) / c) * 1e3 for ch_i in shown_idx]
        ys_shown = [plot_row * 1.65 + 0.55 for plot_row in range(len(shown_idx))]
        ax_b.plot(taus_shown, ys_shown, "--", color=ORANGE, lw=1.4, label=f"Wavefront tilt: tau_n = x_n sin(+{theta0_deg:.0f}°)/c")

        # Coherently aligned average across ALL 32 channels at top
        summed = np.zeros_like(t_s)
        for ch_i in range(32):
            wavelet_aligned = np.sinc(2000.0 * t_s) * np.cos(2.0 * math.pi * 5000.0 * t_s)
            summed += (wavelet_aligned + 0.28 * rng.standard_normal(t_s.size)) / 32.0
        y_sum = 5 * 1.65 + 0.35
        ax_b.axhline(y_sum - 0.72, color="#94a3b8", lw=1.0, linestyle=":")
        ax_b.plot(t_ms, y_sum + 0.95 * summed, color=GREEN, lw=1.6, label="Aligned 32-ch sum: +15.1 dB array gain!")
        ax_b.text(-2.42, y_sum + 0.48, "Beam (+25.0°)\naligned sum", fontsize=8.3, fontweight="bold", color=GREEN)
        ax_b.text(
            1.15, y_sum + 0.32,
            "Signal adds in phase (32x amp)\nNoise averages down (sqrt(32)x)\nSNR gain = 10 log10(32) = +15.1 dB",
            fontsize=8.0, bbox=BOX_GOOD,
        )

        ax_b.set_xlim(-2.5, 4.5)
        ax_b.set_ylim(-0.9, y_sum + 1.45)
        ax_b.set_yticks([])
        ax_b.set_xlabel("Relative arrival time  (milliseconds)   [ total tilt across 4.65 m @ +25° is 1.31 ms = 134 ADC samples ]")
        ax_b.set_title("B. Delay-and-Sum Steering: Software Shifts Channels by tau_n(theta_0)", loc="left", pad=8)
        ax_b.legend(loc="lower right", fontsize=8.2, framealpha=0.94)

        # ---- Panel C (bottom right): One steered beam vs ALL 241 simultaneous beams ----
        ax_c = fig.add_subplot(gs[1, 1])
        ax_c.set_aspect("equal")
        _style_ax(ax_c, grid=False)
        ax_c.set_xlim(-1.14, 1.24)
        ax_c.set_ylim(-1.16, 1.30)
        ax_c.set_xlabel("Starboard cross-track  +y / R")
        ax_c.set_ylabel("Along-hull forward  +x / R  (bow is UP)")
        ax_c.set_title("C. All 241 Beams Form Simultaneously (Zero Scanning!)", loc="center", pad=8)

        # Draw 120-deg starboard sector boundary [-60, +60] deg
        ang_grid = np.linspace(-60.0, 60.0, 361)
        ax_c.plot(np.cos(np.radians(ang_grid)), np.sin(np.radians(ang_grid)), color="#94a3b8", lw=1.1, linestyle="--")
        for b_deg in (-60, -30, 0, 30, 60):
            br = math.radians(b_deg)
            ax_c.plot([0.0, 1.02 * math.cos(br)], [0.0, 1.02 * math.sin(br)], color="#cbd5e1", lw=0.8)
            ax_c.text(1.10 * math.cos(br), 1.10 * math.sin(br), f"{b_deg:+d}°", ha="center", va="center", fontsize=8.2, color=MUTED)

        # Draw translucent fan of simultaneous beams (every 3 deg for crisp visual representation of the 241-beam bank)
        scan_deg = np.linspace(-80.0, 80.0, 801)
        for steer_fan in np.arange(-60.0, 60.1, 3.0):
            resp_db = line_array_factor_db(scan_deg, 32, d_ship, 5000.0, steer_deg=float(steer_fan), window="hann", floor_db=-25.0)
            r_norm = np.maximum(0.0, (resp_db + 25.0) / 25.0)
            keep = r_norm > 0.05
            xs = r_norm[keep] * np.cos(np.radians(scan_deg[keep]))
            ys = r_norm[keep] * np.sin(np.radians(scan_deg[keep]))
            ax_c.plot(xs, ys, color=AQUA, lw=0.65, alpha=0.35)

        # Highlight ONE specific beam at +25 deg in bold Blue/Orange
        resp_one = line_array_factor_db(scan_deg, 32, d_ship, 5000.0, steer_deg=25.0, window="uniform", floor_db=-25.0)
        r_one = np.maximum(0.0, (resp_one + 25.0) / 25.0)
        xs1 = r_one * np.cos(np.radians(scan_deg))
        ys1 = r_one * np.sin(np.radians(scan_deg))
        ax_c.fill(xs1, ys1, color=BLUE, alpha=0.26)
        ax_c.plot(xs1, ys1, color=BLUE, lw=2.0, label="1 beam @ +25° (3.2° uniform / 5.4° Hann FWHM)")

        # Draw hull & 32-element flank array along y=0 (vertical axis in plot is +x bow!)
        ax_c.add_patch(FancyBboxPatch((-0.24, -0.30), 0.22, 0.60, boxstyle="round,pad=0.03", facecolor="#e2e8f0", edgecolor=SLATE, lw=1.3))
        ax_c.plot(np.zeros(12), np.linspace(-0.23, 0.23, 12), "s", color=ORANGE, ms=3.5)
        ax_c.text(-0.13, 0.0, "Vehicle\nhull\n(32 el)", ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK)
        ax_c.annotate("", xy=(-0.13, 0.55), xytext=(-0.13, 0.34), arrowprops=dict(arrowstyle="->", lw=1.5, color=INK))
        ax_c.text(-0.13, 0.59, "Bow (+x)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=INK)

        ax_c.text(
            -1.09, -0.76,
            "Key insight:\n"
            "* TX projector illuminates the whole\n"
            "  starboard sector in ONE ping.\n"
            "* GPU applies 241 delay tables\n"
            "  ([-60°, +60°] @ 0.5° spacing)\n"
            "  to the SAME recorded channels.\n"
            "* Adjacent 0.5° beams overlap >90%:\n"
            "  zero blind gaps between beams!",
            fontsize=7.9, va="center", bbox=BOX_INFO,
        )
        ax_c.legend(loc="upper left", fontsize=7.9, framealpha=0.95)

        return _save(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 2: Main Lobes, Sidelobes, Port/Starboard Mirror & Grating Lobes
# ---------------------------------------------------------------------------


def draw_02_lobes_shading_and_grating(out_path: Path) -> Path:
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(16.8, 10.4))
        _header(
            fig,
            "2. Main Lobes, Sidelobe Leakage, Port/Starboard Mirror & Grating Lobes (Spatial Aliasing)",
            "Why aperture shading trades width for dynamic range, why a 1-D line hears behind itself, and why pitch d vs lambda_min sets a hard steering limit",
        )
        gs = gridspec.GridSpec(
            2, 2, figure=fig, left=0.055, right=0.965, bottom=0.068, top=0.875, hspace=0.38, wspace=0.25
        )

        # ---- Panel A (top left): Rectangular (-13.3 dB) vs Hann (-31.5 dB) shading ----
        ax_a = fig.add_subplot(gs[0, 0])
        _style_ax(ax_a)
        ang = np.linspace(-35.0, 35.0, 2801)
        db_unif = line_array_factor_db(ang, 32, 0.15, 5000.0, steer_deg=0.0, window="uniform", floor_db=-50.0)
        db_hann = line_array_factor_db(ang, 32, 0.15, 5000.0, steer_deg=0.0, window="hann", floor_db=-50.0)
        ax_a.plot(ang, db_unif, color=ORANGE, lw=1.7, label="Uniform weights: 3.17° FWHM, -13.3 dB 1st sidelobe")
        ax_a.plot(ang, db_hann, color=BLUE, lw=2.0, label="Hann taper (`live.py` default): 5.38° FWHM, -31.5 dB sidelobe")
        ax_a.axhline(-13.26, color=ORANGE, lw=0.9, linestyle="--", alpha=0.8)
        ax_a.axhline(-31.47, color=BLUE, lw=0.9, linestyle="--", alpha=0.8)
        ax_a.annotate(
            "-13.3 dB sidelobe:\na loud +25 dB ship leaks into\nneighbouring beams at +11.7 dB!",
            xy=(4.8, -13.3), xytext=(10.5, -9.5),
            fontsize=8.0, color=ORANGE, bbox=BOX_WARN,
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2),
        )
        ax_a.annotate(
            "-31.5 dB Hann sidelobe:\n18.2 dB cleaner suppression\n(at cost of 1.7x wider mainlobe)",
            xy=(8.1, -31.5), xytext=(11.0, -39.5),
            fontsize=8.0, color=BLUE, bbox=BOX_INFO,
            arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2),
        )
        ax_a.set_xlim(-35.0, 35.0)
        ax_a.set_ylim(-48.0, 2.5)
        ax_a.set_xlabel("Azimuth from broadside  theta  (deg)")
        ax_a.set_ylabel("Receive array response  (dB)")
        ax_a.set_title("A. Aperture Shading @ 5 kHz (32 x 0.15 m = 4.80 m): Width vs Sidelobes", loc="left", pad=8)
        ax_a.legend(loc="lower left", fontsize=8.0, framealpha=0.95)

        # ---- Panel B (top right): 360-deg top-down Port/Starboard Mirror Ambiguity & Hull Baffle ----
        ax_b = fig.add_subplot(gs[0, 1])
        ax_b.set_aspect("equal")
        _style_ax(ax_b, grid=False)
        ax_b.set_xlim(-1.32, 1.32)
        ax_b.set_ylim(-1.26, 1.36)
        phi = np.linspace(0.0, 2.0 * math.pi, 1441)
        sin_az = np.sin(phi)
        s0 = math.sin(math.radians(30.0))
        xs_el = (np.arange(32) - 15.5) * 0.15
        w_h = np.hanning(34)[1:-1]
        w_h /= w_h.sum()
        k5 = 2.0 * math.pi * 5000.0 / 1500.0
        af_360 = np.abs(np.exp(1j * k5 * np.outer(sin_az - s0, xs_el)) @ w_h)
        af_db = np.maximum(20.0 * np.log10(np.maximum(af_360, 1e-6)), -35.0)
        r_360 = (af_db + 35.0) / 35.0

        # Reference circles
        for r_ring in (0.5, 1.0):
            c_ring = Circle((0, 0), r_ring, fill=False, edgecolor="#cbd5e1", linestyle=":", lw=0.9)
            ax_b.add_patch(c_ring)
        ax_b.axvline(0.0, color=SLATE, lw=1.2, linestyle="--")

        stbd_mask = np.cos(phi) >= 0.0
        ax_b.plot(r_360 * np.cos(phi), r_360 * np.sin(phi), color=RED, lw=1.4, linestyle="--", alpha=0.8, label="Unbaffled 1-D line: 0 dB Port twin!")
        ax_b.fill(
            np.where(stbd_mask, r_360 * np.cos(phi), 0.0),
            np.where(stbd_mask, r_360 * np.sin(phi), 0.0),
            color=BLUE, alpha=0.25,
        )
        ax_b.plot(
            np.where(stbd_mask, r_360 * np.cos(phi), np.nan),
            np.where(stbd_mask, r_360 * np.sin(phi), np.nan),
            color=BLUE, lw=2.1, label="Hull-baffled face: Starboard only",
        )
        ax_b.add_patch(Rectangle((-0.14, -0.34), 0.14, 0.68, facecolor="#cbd5e1", edgecolor=INK, lw=1.2, zorder=4))
        ax_b.annotate(
            "9x2 m hull\nbaffle",
            xy=(-0.07, -0.22), xytext=(0.42, -0.38),
            ha="center", va="center", fontsize=7.8, fontweight="bold", bbox=BOX_WHITE,
            arrowprops=dict(arrowstyle="->", color=INK, lw=1.1),
        )
        ax_b.text(0.68, 0.80, "Intended lobe\n(+30° Starboard)", color=BLUE, fontweight="bold", fontsize=8.3, ha="center")
        ax_b.text(-0.68, 0.80, "Port mirror twin!\n(150° / +30° Port)", color=RED, fontweight="bold", fontsize=8.3, ha="center")
        ax_b.text(
            0.0, -0.96,
            "1-D line arrays only sense delay along x (+bow), which depends on sin(az).\n"
            "Towed line arrays hear port & starboard equally; Popoto mounts on a\n"
            "solid vehicle face (`look: starboard`) to block the port mirror lobe.",
            ha="center", va="center", fontsize=7.8, bbox=BOX_WHITE,
        )
        ax_b.set_xticks([])
        ax_b.set_yticks([])
        ax_b.set_title("B. 360° Pattern Steered to +30°: Port/Starboard Mirror", loc="center", pad=8)
        ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=1, fontsize=7.6, framealpha=0.94)

        # ---- Panel C1 (bottom left): Grating Lobe Spawn at 6 kHz (d = 0.15 m shipped vs d = 0.19 m stretched) ----
        ax_c1 = fig.add_subplot(gs[1, 0])
        _style_ax(ax_c1)
        az_full = np.linspace(-90.0, 90.0, 3601)
        db_ship_6k = line_array_factor_db(az_full, 32, 0.15, 6000.0, steer_deg=60.0, window="hann", floor_db=-42.0)
        db_wide_6k = line_array_factor_db(az_full, 32, 0.19, 6000.0, steer_deg=60.0, window="hann", floor_db=-42.0)
        ax_c1.plot(az_full, db_ship_6k, color=BLUE, lw=1.9, label="Shipped d = 0.15 m (d/lam = 0.60 @ 6 kHz): alias @ -53.2°")
        ax_c1.plot(az_full, db_wide_6k, color=RED, lw=1.7, linestyle="--", label="Stretched d = 0.19 m (d/lam = 0.76 @ 6 kHz): alias @ -26.7°!")
        ax_c1.axvline(60.0, color=GREEN, lw=1.2, linestyle=":")
        ax_c1.annotate(
            "Steered mainlobe\n(+60.0°)",
            xy=(60.0, 0.0), xytext=(24.0, -5.5),
            fontsize=8.0, fontweight="bold", color=GREEN, bbox=BOX_GOOD,
            arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.2),
        )
        ax_c1.annotate(
            "0 dB Grating Lobe @ -26.7°\n(if stretched to d = 0.19 m!)\narcsin(sin 60° - 0.25/0.19)",
            xy=(-26.73, 0.0), xytext=(-18.0, -16.5),
            fontsize=8.0, color=RED, bbox=BOX_WARN,
            arrowprops=dict(arrowstyle="->", color=RED, lw=1.3),
        )
        ax_c1.annotate(
            "0 dB Grating Lobe @ -53.2°\n(shipped d = 0.15 m, `sonar-68e`)\narcsin(sin 60° - 0.25/0.15)",
            xy=(-53.2, 0.0), xytext=(-87.0, -23.5),
            fontsize=8.0, color=BLUE, bbox=BOX_INFO,
            arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.3),
        )
        ax_c1.set_xlim(-90.0, 90.0)
        ax_c1.set_ylim(-42.0, 3.5)
        ax_c1.set_xlabel("True arrival bearing  theta  (deg from broadside)")
        ax_c1.set_ylabel("Narrowband 6 kHz response  (dB)")
        ax_c1.set_title("C1. Spatial Aliasing @ 6 kHz When Steered to +60° (0 dB False Bearing!)", loc="left", pad=8)
        ax_c1.legend(loc="lower right", fontsize=7.8, framealpha=0.95)

        # ---- Panel C2 (bottom right): Alias-Free Steering Map |theta_0| vs Frequency ----
        ax_c2 = fig.add_subplot(gs[1, 1])
        _style_ax(ax_c2)
        f_khz = np.linspace(3.5, 6.5, 400)
        lim_015 = [grating_free_limit_deg(f * 1e3, 0.15) for f in f_khz]
        lim_019 = [grating_free_limit_deg(f * 1e3, 0.19) for f in f_khz]
        lim_0125 = [grating_free_limit_deg(f * 1e3, 0.125) for f in f_khz]

        ax_c2.axvspan(4.0, 6.0, color="#fef9c3", alpha=0.35, label="Popoto transmit band (4–6 kHz)")
        ax_c2.axhline(60.0, color=SLATE, lw=1.3, linestyle="--", label="Shipped steering sector limit (±60°)")
        ax_c2.plot(f_khz, lim_0125, color=GREEN, lw=1.8, linestyle="-.", label="d = 0.125 m (lam_min/2): ±90° alias-free across 4–6 kHz")
        ax_c2.plot(f_khz, lim_015, color=BLUE, lw=2.2, label="Shipped d = 0.15 m (4.65 m): ±90° @ 5 kHz, ±41.8° @ 6 kHz")
        ax_c2.plot(f_khz, lim_019, color=RED, lw=2.0, linestyle="--", label="Stretched d = 0.19 m (5.89 m): ±35.4° @ 5 kHz, ±18.4° @ 6 kHz")

        pts = [
            (6.0, grating_free_limit_deg(6000.0, 0.15), 6.04, 44.5, BLUE, "41.8° @ 6 kHz\n(d=0.15 m)"),
            (6.0, grating_free_limit_deg(6000.0, 0.19), 6.04, 21.0, RED, "18.4° @ 6 kHz\n(d=0.19 m)"),
            (5.0, grating_free_limit_deg(5000.0, 0.19), 5.05, 38.0, RED, "35.4° @ 5 kHz"),
            (4.0, grating_free_limit_deg(4000.0, 0.19), 4.06, 78.5, RED, "77.0° @ 4 kHz"),
        ]
        for fx, ly, tx, ty, col, txt in pts:
            ax_c2.plot([fx], [ly], "o", color=col, ms=5.5)
            ax_c2.text(tx, ty, txt, fontsize=7.8, color=col, fontweight="bold")

        ax_c2.set_xlim(3.5, 6.72)
        ax_c2.set_ylim(0.0, 96.0)
        ax_c2.set_xlabel("Acoustic frequency  f  (kHz)")
        ax_c2.set_ylabel("Max alias-free steer  |theta_0|  (deg)")
        ax_c2.set_title("C2. Grating-Lobe-Free Steering Limit: arcsin(c / (f * d) - 1)", loc="left", pad=8)
        ax_c2.legend(loc="lower left", fontsize=7.7, framealpha=0.95)

        return _save(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 3: 3-D Volumetric Beams, Unequal-Row Vernier Depth & Multipath Timing
# ---------------------------------------------------------------------------


def draw_03_3d_beams_and_vernier_depth(out_path: Path) -> Path:
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(16.8, 10.8))
        _header(
            fig,
            "3. 3-D Volumetric Beams, Why 1 Row Cannot Read Depth, Unequal Vernier Rows & Lloyd's Mirror",
            "How 1x32 forms a vertical 'taco shell', how 3x32 unequal spacing kills vertical grating twins, and how surface-bounce timing encodes depth",
        )
        gs = gridspec.GridSpec(
            2, 2, figure=fig, left=0.055, right=0.955, bottom=0.065, top=0.880, hspace=0.44, wspace=0.25,
            height_ratios=[1.05, 0.98]
        )

        az_g = np.radians(np.linspace(-40.0, 40.0, 95))
        el_g = np.radians(np.linspace(-75.0, 75.0, 95))
        AZ, EL = np.meshgrid(az_g, el_g)
        xs_row = (np.arange(32) - 15.5) * 0.15
        w_az = np.hanning(34)[1:-1]
        w_az /= w_az.sum()
        k5 = 2.0 * math.pi * 5000.0 / 1500.0
        ux = np.cos(EL) * np.sin(AZ)
        uz = np.sin(EL)
        af_az = np.abs(np.exp(1j * k5 * (ux[..., None] * xs_row)) @ w_az)

        # Panel A1: 1x32 Taco Shell
        ax_3d1 = fig.add_subplot(gs[0, 0], projection="3d")
        ax_3d1.set_facecolor(SURFACE)
        r_1row = np.maximum(0.0, (20.0 * np.log10(np.maximum(af_az, 1e-4)) + 28.0) / 28.0)
        X1 = r_1row * np.cos(EL) * np.cos(AZ)
        Y1 = r_1row * np.cos(EL) * np.sin(AZ)
        Z1 = r_1row * np.sin(EL)
        ax_3d1.plot_surface(Y1, X1, Z1, cmap="Blues", rstride=2, cstride=2, alpha=0.86, edgecolor="none", antialiased=True)
        for el_t, col_t in ((8.0, ORANGE), (-32.0, RED)):
            er = math.radians(el_t)
            ax_3d1.scatter([0.0], [math.cos(er)], [math.sin(er)], color=col_t, s=55, depthshade=False)
        ax_3d1.view_init(elev=22, azim=-132)
        ax_3d1.set_xlim(-0.75, 0.75)
        ax_3d1.set_ylim(0.0, 1.05)
        ax_3d1.set_zlim(-0.9, 0.9)
        ax_3d1.set_xticks([-0.5, 0.0, 0.5])
        ax_3d1.set_yticks([0.0, 0.5, 1.0])
        ax_3d1.set_zticks([-0.5, 0.0, 0.5])
        ax_3d1.set_xlabel("Along-hull x", labelpad=4, fontsize=8.1)
        ax_3d1.set_ylabel("Starboard y", labelpad=4, fontsize=8.1)
        ax_3d1.set_zlabel("Up -z", labelpad=5, fontsize=8.1)
        ax_3d1.text2D(0.50, 0.98, "A1. 1x32 Single Row: 3-D 'Taco-Shell' Fan", transform=ax_3d1.transAxes, ha="center", fontsize=10.5, fontweight="bold", color=INK)
        ax_3d1.text2D(
            0.50, -0.14,
            "Sharp horizontally (3.2° uniform / 5.4° Hann), BLIND vertically (180° fan):\n"
            "surface ship (orange) & deep submarine (red) land in the EXACT same beam!",
            transform=ax_3d1.transAxes, ha="center", va="top", fontsize=7.9, bbox=BOX_WARN,
        )

        # Panel A2: 3x32 Stacked Planar Array (Wideband 4-6 kHz)
        ax_3d2 = fig.add_subplot(gs[0, 1], projection="3d")
        ax_3d2.set_facecolor(SURFACE)
        z_ship = np.array([-0.75, -0.20, 0.75])
        freqs_wb = np.linspace(4000.0, 6000.0, 9)
        fw = 1.0 / (freqs_wb**2)
        fw /= fw.sum()
        p_3d = np.zeros_like(AZ)
        for f_i, wf_i in zip(freqs_wb, fw):
            ki = 2.0 * math.pi * f_i / 1500.0
            af_h = np.abs(np.exp(1j * ki * (ux[..., None] * xs_row)) @ w_az)
            af_v = np.abs(np.mean(np.exp(1j * ki * (uz[..., None] * z_ship)), axis=-1))
            p_3d += wf_i * ((af_h * af_v) ** 2)
        r_3row = np.maximum(0.0, (10.0 * np.log10(np.maximum(p_3d, 1e-6)) + 28.0) / 28.0)
        X3 = r_3row * np.cos(EL) * np.cos(AZ)
        Y3 = r_3row * np.cos(EL) * np.sin(AZ)
        Z3 = r_3row * np.sin(EL)
        ax_3d2.plot_surface(Y3, X3, Z3, cmap="YlGnBu", rstride=2, cstride=2, alpha=0.90, edgecolor="none", antialiased=True)
        ax_3d2.view_init(elev=22, azim=-132)
        ax_3d2.set_xlim(-0.75, 0.75)
        ax_3d2.set_ylim(0.0, 1.05)
        ax_3d2.set_zlim(-0.9, 0.9)
        ax_3d2.set_xticks([-0.5, 0.0, 0.5])
        ax_3d2.set_yticks([0.0, 0.5, 1.0])
        ax_3d2.set_zticks([-0.5, 0.0, 0.5])
        ax_3d2.set_xlabel("Along-hull x", labelpad=4, fontsize=8.1)
        ax_3d2.set_ylabel("Starboard y", labelpad=4, fontsize=8.1)
        ax_3d2.set_zlabel("Up -z", labelpad=5, fontsize=8.1)
        ax_3d2.text2D(0.50, 0.98, "A2. 3x32 Unequal Face (1.50 m = 5 lam): 3-D Pencil Beam", transform=ax_3d2.transAxes, ha="center", fontsize=10.5, fontweight="bold", color=INK)
        ax_3d2.text2D(
            0.50, -0.14,
            "1.50 m vertical height focuses a 10.2° vertical beam! Stage 1 sums row powers\n"
            "incoherently (0 blind spots); Stage 2 steers 121 elevation beams [-30°, +30°].",
            transform=ax_3d2.transAxes, ha="center", va="top", fontsize=7.9, bbox=BOX_GOOD,
        )

        # ---- Panel B (bottom left): Equal {0, 0.75, 1.50} m vs Unequal Vernier {0, 0.55, 1.50} m & {0, 0.42, 1.50} m ----
        ax_b = fig.add_subplot(gs[1, 0])
        _style_ax(ax_b)
        el_scan = np.linspace(-32.0, 32.0, 1601)
        freqs_band = np.linspace(4000.0, 6000.0, 41)
        db_equal = vertical_array_factor_db(el_scan, [0.0, 0.75, 1.50], freqs_band, steer_el_deg=0.0, floor_db=-22.0)
        db_ship = vertical_array_factor_db(el_scan, [0.0, 0.55, 1.50], freqs_band, steer_el_deg=0.0, floor_db=-22.0)
        db_042 = vertical_array_factor_db(el_scan, [0.0, 0.42, 1.50], freqs_band, steer_el_deg=0.0, floor_db=-22.0)

        ax_b.axvspan(-12.0, 12.0, color="#dcfce7", alpha=0.35, label="Typical ray-bounded water sector (±12°)")
        ax_b.plot(el_scan, db_equal, color=RED, lw=1.8, linestyle="--", label="Equal rows {0, 0.75, 1.50} m: -1.5 dB wb (0 dB @ 5 kHz)!")
        ax_b.plot(el_scan, db_ship, color=BLUE, lw=2.2, label="Shipped Vernier {0, 0.55, 1.50} m: max repeat -4.2 dB")
        ax_b.plot(el_scan, db_042, color=AQUA, lw=1.6, linestyle="-.", label="Alt Vernier {0, 0.42, 1.50} m: aliases staggered")

        ax_b.annotate(
            "Equal 0.75 m = 2.5 lam:\ngrating twin @ ±23.6° (0 dB @ 5 kHz,\n-1.5 dB wideband across 4–6 kHz!)",
            xy=(24.4, -1.51), xytext=(4.2, -3.5),
            fontsize=7.7, color=RED, bbox=BOX_WARN,
            arrowprops=dict(arrowstyle="->", color=RED, lw=1.2),
        )
        ax_b.annotate(
            "Unequal baselines (0.55, 0.95, 1.50 m)\nhave NO common period -> 1 unique peak!",
            xy=(20.2, -4.2), xytext=(-30.5, -18.8),
            fontsize=7.8, color=BLUE, bbox=BOX_INFO,
            arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2),
        )
        ax_b.set_xlim(-32.0, 32.0)
        ax_b.set_ylim(-21.0, 2.5)
        ax_b.set_xlabel("Elevation angle  phi  (deg, positive UP)")
        ax_b.set_ylabel("Wideband 4–6 kHz elevation response  (dB)")
        ax_b.set_title("B. Why Popoto Uses Unequal Row Spacing (Vernier Alias Suppression)", loc="left", pad=8)
        ax_b.legend(loc="upper left", fontsize=7.5, framealpha=0.95)

        # ---- Panel C (bottom right): Lloyd's Mirror R^-4 Roll-off & Surface-Bounce Depth Timing ----
        ax_c = fig.add_subplot(gs[1, 1])
        _style_ax(ax_c)
        r_km = np.linspace(0.5, 12.0, 2400)
        r_m = r_km * 1e3
        lm_ship = lloyd_mirror_gain_db(r_m, z_own_m=30.0, z_target_m=5.0, freq_hz=5000.0)
        lm_sub = lloyd_mirror_gain_db(r_m, z_own_m=30.0, z_target_m=80.0, freq_hz=5000.0)
        ax_c.axhline(0.0, color=SLATE, lw=1.0, linestyle=":")
        ax_c.plot(r_km, lm_sub, color=AQUA, lw=0.9, alpha=0.55, label="Deep target (z_t=80 m, z_own=30 m): rapid +6 dB fringes")
        ax_c.plot(r_km, lm_ship, color=ORANGE, lw=2.1, label="Shallow ship (z_t=5 m, z_own=30 m): Lloyd's mirror fade!")

        ax_c_r = ax_c.twinx()
        ax_c_r.spines["top"].set_visible(False)
        dt_sub_ms = surface_bounce_delay_s(r_m, 30.0, 80.0, two_way=False) * 1e3
        ax_c_r.plot(r_km, dt_sub_ms, color=NAVY, lw=1.8, linestyle="--", label="dt_surf (z_t=80 m): > 0.5 ms to 6.4 km!")
        ax_c_r.axhline(0.5, color=GREEN, lw=1.2, linestyle="-.", label="HFM pulse width 1/B = 0.5 ms")
        ax_c_r.set_ylabel("One-way surface-bounce lag  dt  (ms)", color=NAVY)
        ax_c_r.tick_params(axis="y", colors=NAVY)
        ax_c_r.set_ylim(0.0, 6.2)

        ax_c.text(
            4.55, -10.8,
            "Air-water boundary flips phase 180° (mu = -1):\n"
            "* Shallow z_t=5 m @ 12 km: dt = 0.017 ms << 1/f_c,\n"
            "  direct & surface rays CANCEL (-11.4 dB 2-way, R^-4!).\n"
            "* Deep z_t=80 m: dt = 2 z_own z_t/(c R) > 0.5 ms\n"
            "  out to 6.4 km -> two resolved peaks measure z_t\n"
            "  EVEN WITH ONE ROW (`multipath_depth.py`)!",
            fontsize=7.6, va="center", bbox=BOX_WHITE, zorder=6,
        )
        ax_c.set_xlim(0.5, 12.0)
        ax_c.set_ylim(-23.0, 9.2)
        ax_c.set_xlabel("Horizontal range  R  (km)")
        ax_c.set_ylabel("One-way Lloyd's mirror factor  (dB re 1/R)")
        ax_c.set_title("C. Lloyd's Mirror Cancellation & Surface-Bounce Depth Lag (z_own = 30 m)", loc="left", pad=8)
        lines1, labels1 = ax_c.get_legend_handles_labels()
        lines2, labels2 = ax_c_r.get_legend_handles_labels()
        ax_c.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7.2, framealpha=0.95)

        return _save(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 4: Sound Speed Profiles c(z), Snell Refraction, Shadow Zones & Surface Ducts
# ---------------------------------------------------------------------------


def draw_04_sound_velocity_and_refraction(out_path: Path) -> Path:
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(16.8, 10.5))
        _header(
            fig,
            "4. Sound Speed Profiles c(z), Snell's Law Refraction, Shadow Zones & 12 km Depth Bias",
            "Waves ALWAYS bend toward SLOWER sound speed: why summer thermoclines hide surface ships and why 12 km depth needs a profile",
        )
        gs = gridspec.GridSpec(
            2, 2, figure=fig, left=0.055, right=0.965, bottom=0.068, top=0.875, hspace=0.38, wspace=0.25,
            width_ratios=[0.88, 1.25]
        )

        # ---- Panel A (top left): Why c(z) varies (Temperature vs Pressure) + Snell's Law intuition ----
        ax_a = fig.add_subplot(gs[0, 0])
        _style_ax(ax_a)
        # Plot shipped `temperate_climatology.yaml` (popoto_face_3x32.yaml) extended with hydrostatic gradient
        z_clim = np.array([0.0, 50.0, 200.0, 600.0, 1000.0, 1600.0])
        c_clim = np.array([1510.0, 1509.0, 1492.0, 1486.0, 1492.0, 1502.2])
        ax_a.plot(c_clim, z_clim, color=BLUE, lw=2.4, label="`temperate_climatology` + deep pressure")
        ax_a.axhspan(0.0, 50.0, color="#dbeafe", alpha=0.35)
        ax_a.axhspan(50.0, 600.0, color="#ffedd5", alpha=0.38)
        ax_a.axhspan(600.0, 1600.0, color="#f1f5f9", alpha=0.55)

        ax_a.text(1485.0, 38.0, "1. Mixed Layer (0–50 m): wind-stirred", fontsize=7.9, color=NAVY, fontweight="bold", bbox=BOX_WHITE)
        ax_a.text(
            1495.5, 310.0,
            "2. Thermocline (50–600 m):\nCooling dominates (~ +4.0 m/s per °C)\n-> sound slows down with depth!\n-> rays bend DOWNWARD",
            fontsize=8.0, color=ORANGE, bbox=BOX_WARN,
        )
        ax_a.text(
            1493.5, 1180.0,
            "3. Deep Isothermal (> 600 m):\nHydrostatic pressure dominates\n(+0.017 m/s per metre = +17 m/s/km)\n-> rays bend UPWARD!",
            fontsize=8.0, color=GREEN, bbox=BOX_GOOD,
        )
        ax_a.plot([1486.0], [600.0], "o", color=RED, ms=6.5, zorder=5)
        ax_a.text(1486.9, 635.0, "Sound-channel minimum (1486 m/s)", fontsize=8.0, color=RED, fontweight="bold")

        ax_a.invert_yaxis()
        ax_a.set_xlim(1483.0, 1514.0)
        ax_a.set_ylim(1600.0, 0.0)
        ax_a.set_xlabel("Sound speed  c(z)  (m/s)   [ Mackenzie 1981: T, S, depth ]")
        ax_a.set_ylabel("Depth  z  (m, positive down)")
        ax_a.set_title("A. What Shapes c(z)? Temperature vs Pressure + Snell's Law", loc="left", pad=8)

        # ---- Panel B (top right): Summer Downward-Refracting Shelf (`summer_60m_mud_profile`) ----
        ax_b = fig.add_subplot(gs[0, 1])
        _style_ax(ax_b)
        prof_sum = raytrace.Profile([0.0, 15.0, 30.0, 60.0], [1522.0, 1520.0, 1492.0, 1490.0], water_depth=60.0)
        r_max_sum = 8000.0
        # Soft mud (`c_b = 1500 m/s`) absorbs steep bottom bounces rapidly: use exact `ray.n_bottom` count!
        rs_sum = np.linspace(0.0, r_max_sum, 320)
        for a_deg in np.linspace(-4.2, 3.8, 25):
            ang_r = math.radians(float(a_deg))
            zs_s = np.empty_like(rs_sum)
            nb_s = np.zeros(rs_sum.size, dtype=int)
            zs_s[0] = 10.0
            for k_i, rv in enumerate(rs_sum[1:], start=1):
                q = raytrace.trace(prof_sum, 10.0, ang_r, float(rv))
                zs_s[k_i] = q.z
                nb_s[k_i] = q.n_bottom
            m0 = nb_s == 0
            m1 = nb_s == 1
            ax_b.plot(rs_sum[m0] / 1e3, zs_s[m0], color=BLUE, lw=1.3, alpha=0.88)
            if np.any(m1):
                ax_b.plot(rs_sum[m1] / 1e3, zs_s[m1], color="#94a3b8", lw=0.85, linestyle=":", alpha=0.38)

        ax_b.add_patch(Rectangle((2.5, 0.0), 5.5, 14.5, facecolor="#fee2e2", edgecolor=RED, linestyle="--", lw=1.3, alpha=0.72, zorder=3))
        ax_b.text(
            4.85, 7.2,
            "ACOUSTIC SHADOW ZONE (z < 14.5 m, R > 2.5 km)\n"
            "Warm top (1522 m/s) over cold mud (1490 m/s) bends\n"
            "EVERY ray downward into the absorbing mud!",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=RED, zorder=5,
        )
        ax_b.plot([0.0], [10.0], "s", color=ORANGE, ms=7.0, zorder=6)
        ax_b.text(0.16, 8.8, "Ownship\n(z=10 m)", fontsize=8.0, fontweight="bold", color=ORANGE, bbox=BOX_WHITE, zorder=6)
        ax_b.plot([7.2], [5.0], "^", color=RED, ms=8.0, zorder=6)
        ax_b.annotate(
            "Surface ship (z=5 m)\nUNREACHABLE in shadow!",
            xy=(7.2, 6.2), xytext=(6.35, 23.5),
            ha="center", fontsize=7.9, color=RED, fontweight="bold", bbox=BOX_WARN, zorder=6,
            arrowprops=dict(arrowstyle="->", color=RED, lw=1.2),
        )
        ax_b.fill_between([0.0, 8.0], 60.0, 65.0, color="#d6d3d1", zorder=4)
        ax_b.text(4.0, 62.8, "Soft Mud Seabed (c_b = 1500 m/s: steep bounces absorbed)", ha="center", va="center", fontsize=8.0, color=INK, zorder=5)

        ax_b.set_xlim(0.0, 8.0)
        ax_b.set_ylim(65.0, 0.0)
        ax_b.set_xlabel("Horizontal range  R  (km)   [ solid blue: direct/surface rays | dotted grey: 1st attenuated mud bounce ]")
        ax_b.set_ylabel("Depth  z  (m)")
        ax_b.set_title("B. Summer Thermocline (`summer_60m_mud_profile`): Downward Refraction & Shadow Zone", loc="left", pad=8)

        # ---- Panel C1 (bottom left): Winter Isothermal Mixed-Layer Surface Duct ----
        ax_c1 = fig.add_subplot(gs[1, 0])
        _style_ax(ax_c1)
        prof_duct = raytrace.Profile([0.0, 80.0, 200.0], [1500.0, 1501.36, 1490.0], water_depth=200.0)
        for a_deg in np.linspace(-2.8, 2.8, 19):
            rs, zs, _ = trace_ray_polyline(prof_duct, z0_m=25.0, launch_deg=float(a_deg), r_max_m=12000.0, n_samples=500)
            trapped = np.max(zs) <= 80.5
            ax_c1.plot(rs / 1e3, zs, color=GREEN if trapped else SLATE, lw=1.25 if trapped else 0.85, alpha=0.85 if trapped else 0.45)
        ax_c1.axhline(80.0, color=ORANGE, lw=1.3, linestyle="--")
        ax_c1.text(0.35, 95.0, "Sonic Layer Depth (SLD = 80 m, critical angle ±2.4°)", fontsize=7.8, color=ORANGE, fontweight="bold", bbox=BOX_WHITE)
        ax_c1.text(
            6.0, 152.0,
            "Green rays (< 2.4°): trapped in upward-refracting\n"
            "surface duct (cylindrical ~10 log10 R spreading!).\n"
            "Grey rays (> 2.4°): escape below SLD ('split-beam').\n"
            "Gotcha: Sea State 5 bubbles strip duct energy per bounce!",
            ha="center", va="center", fontsize=7.8, bbox=BOX_INFO,
        )
        ax_c1.set_xlim(0.0, 12.0)
        ax_c1.set_ylim(200.0, 0.0)
        ax_c1.set_xlabel("Horizontal range  R  (km)")
        ax_c1.set_ylabel("Depth  z  (m)")
        ax_c1.set_title("C1. Winter Surface Duct: Trapped Mixed-Layer Channel", loc="left", pad=8)

        # ---- Panel C2 (bottom right): Why a Small Ray Bend Causes Huge Depth Error at 12 km (D-293) ----
        ax_c2 = fig.add_subplot(gs[1, 1])
        _style_ax(ax_c2)
        prof_deep = raytrace.Profile([0.0, 30.0, 70.0, 1000.0], [1500.0, 1500.51, 1494.51, 1510.32], water_depth=1000.0)
        ers = raytrace.eigenrays(prof_deep, z_source=225.0, z_receiver=150.0, range_m=12000.0, max_bounces=0)
        er0 = [e for e in ers if e.turns == 1][0]
        rs_true, zs_true, _ = trace_ray_polyline(prof_deep, 225.0, math.degrees(er0.launch), 12000.0, n_samples=400)
        zs_straight = 225.0 + rs_true * math.tan(er0.launch)
        err_12km = float(abs(zs_straight[-1] - zs_true[-1]))

        ax_c2.plot(rs_true / 1e3, zs_true, color=GREEN, lw=2.4, label="True refracted ray (`raytrace.cpp` arc: lands at z_true = 150 m)")
        ax_c2.plot(
            rs_true / 1e3, zs_straight, color=RED, lw=2.0, linestyle="--",
            label=f"Straight line along +3.54° arrival angle: reads {zs_straight[-1]:.0f} m ({err_12km:.0f} m error!)",
        )
        ax_c2.fill_between(rs_true / 1e3, zs_straight, zs_true, color=RED, alpha=0.09)
        ax_c2.plot([0.0], [225.0], "s", color=BLUE, ms=7.0, zorder=5)
        ax_c2.text(0.25, 205.0, "Ownship (225 m)", fontsize=7.9, color=BLUE, fontweight="bold")
        ax_c2.plot([12.0], [150.0], "o", color=GREEN, ms=7.5, zorder=5)
        ax_c2.plot([12.0], [zs_straight[-1]], "x", color=RED, ms=8.5, mew=2.0, zorder=5)

        ax_c2.annotate(
            "Curvature deflection grows as  dz ~ 1/2 (g / c) R^2!\n"
            "At R = 12 km (`D-293` no-dive SSP study):\n"
            " * Straight line (g = 0): > 800 m error even in pressure gradient\n"
            " * Local c0 + 0.017/s (`rung: local`): 148.8 m median |dz| (±2479 m)\n"
            " * Anchored `temperate_climatology`: 16.4 m median |dz| (±70 m)",
            xy=(9.6, 0.5 * (zs_true[320] + zs_straight[320])), xytext=(0.35, 835.0),
            fontsize=7.8, bbox=BOX_GOOD,
            arrowprops=dict(arrowstyle="->", color=INK, lw=1.2),
        )
        ax_c2.set_xlim(0.0, 12.4)
        ax_c2.set_ylim(1040.0, 0.0)
        ax_c2.set_xlabel("Horizontal range  R  (km)")
        ax_c2.set_ylabel("Depth  z  (m)")
        ax_c2.set_title("C2. 12 km Depth Estimation: Curved Ray (`raytrace.cpp`) vs Straight Line", loc="left", pad=8)
        ax_c2.legend(loc="upper left", fontsize=7.7, framealpha=0.95)

        return _save(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 5: Deep-Ocean SOFAR Channel, Convergence Zones (CZ) & Where Popoto Sits
# ---------------------------------------------------------------------------


def draw_05_convergence_zones_and_ocean_regimes(out_path: Path) -> Path:
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(16.8, 10.5))
        _header(
            fig,
            "5. Deep-Ocean SOFAR Channel, Convergence Zones (CZ) & Where Popoto's 12 km Window Sits",
            "How deep pressure refocuses sound into ~55 km & ~110 km rings when Depth Excess exists — and why 4–6 kHz targets the 1.5–12 km window",
        )
        gs = gridspec.GridSpec(
            2, 2, figure=fig, left=0.055, right=0.965, bottom=0.068, top=0.875, hspace=0.38, wspace=0.16,
            width_ratios=[0.30, 1.45], height_ratios=[1.22, 0.88]
        )

        prof_5k = deep_ocean_munk_profile(water_depth_m=5000.0)
        c_surf = float(prof_5k.c(0.0))

        # ---- Panel A1 (top left): Deep Munk + Thermocline c(z) showing Critical Depth & Depth Excess ----
        ax_ssp = fig.add_subplot(gs[0, 0])
        _style_ax(ax_ssp)
        zs_p = np.linspace(0.0, 5000.0, 400)
        cs_p = prof_5k.c(zs_p)
        ax_ssp.plot(cs_p, zs_p / 1e3, color=BLUE, lw=2.3)
        ax_ssp.axvline(c_surf, color=ORANGE, lw=1.2, linestyle="--")
        deep_mask = zs_p > 1000.0
        z_crit_m = float(np.interp(c_surf, cs_p[deep_mask], zs_p[deep_mask]))
        ax_ssp.axhline(z_crit_m / 1e3, color=GREEN, lw=1.3, linestyle="-.")
        ax_ssp.axhspan(z_crit_m / 1e3, 5.0, color="#dcfce7", alpha=0.55)
        ax_ssp.axhline(2.5, color=RED, lw=1.2, linestyle=":")

        ax_ssp.text(1491.5, 1.0, "SOFAR axis\n(1490 m/s)", fontsize=7.7, color=BLUE, fontweight="bold")
        ax_ssp.text(1489.5, 2.36, "If bed = 2.5 km:\nNO depth excess!", fontsize=7.4, color=RED, fontweight="bold", bbox=BOX_WHITE)
        ax_ssp.text(1489.5, z_crit_m / 1e3 - 0.14, f"Critical depth\n({z_crit_m/1e3:.2f} km)", fontsize=7.5, color=GREEN, fontweight="bold", bbox=BOX_WHITE)
        ax_ssp.text(1491.0, 4.32, "DEPTH EXCESS\nc(z) > c(0)\nrays turn freely!", fontsize=7.8, color=GREEN, fontweight="bold")

        ax_ssp.set_xlim(1488.0, 1548.0)
        ax_ssp.set_ylim(5.0, 0.0)
        ax_ssp.set_xlabel("c(z)  (m/s)")
        ax_ssp.set_ylabel("Depth  z  (km)")
        ax_ssp.set_title("A1. Deep Ocean c(z)", loc="left", pad=8)

        # ---- Panel A2 (top right): 0-130 km Ray Trace showing Direct (Popoto), Shadow, 1st CZ & 2nd CZ ----
        ax_cz = fig.add_subplot(gs[0, 1])
        _style_ax(ax_cz)
        r_max_cz = 130_000.0
        for a_deg in np.linspace(-11.5, 11.5, 47):
            if abs(a_deg) < 0.4:
                continue
            rs, zs, r_end = trace_ray_polyline(prof_5k, z0_m=200.0, launch_deg=float(a_deg), r_max_m=r_max_cz, n_samples=750)
            if r_end.n_bottom > 0:
                ax_cz.plot(rs / 1e3, zs / 1e3, color="#cbd5e1", lw=0.65, alpha=0.45, zorder=1)
            elif abs(a_deg) <= 4.2:
                ax_cz.plot(rs / 1e3, zs / 1e3, color=AQUA, lw=0.75, alpha=0.42, zorder=2)
            else:
                ax_cz.plot(rs / 1e3, zs / 1e3, color=BLUE, lw=1.05, alpha=0.72, zorder=3)

        ax_cz.add_patch(Rectangle((1.5, 0.0), 11.2, 0.55, facecolor="#fef08a", edgecolor=ORANGE, lw=2.0, alpha=0.82, zorder=5))
        ax_cz.text(7.1, 0.92, "Popoto Window\n(1.5–12.7 km,\nz <= 500 m)", ha="center", va="top", fontsize=8.3, fontweight="bold", color=ORANGE, bbox=BOX_WARN, zorder=6)

        ax_cz.add_patch(Rectangle((15.0, 0.0), 35.0, 0.45, facecolor="#fee2e2", edgecolor=RED, linestyle="--", lw=1.1, alpha=0.68, zorder=4))
        ax_cz.text(32.5, 0.23, "Deep Refracted Shadow Zone (15–50 km)", ha="center", va="center", fontsize=8.3, fontweight="bold", color=RED, zorder=6)

        for cz_lo, cz_hi, lbl in ((53.0, 63.0, "1st CZ\n(~53–63 km)\n+10..15 dB focus"), (107.0, 121.0, "2nd CZ\n(~107–121 km)")):
            ax_cz.add_patch(Rectangle((cz_lo, 0.0), cz_hi - cz_lo, 0.50, facecolor="#dcfce7", edgecolor=GREEN, lw=1.6, alpha=0.80, zorder=5))
            ax_cz.text(0.5 * (cz_lo + cz_hi), 0.88, lbl, ha="center", va="top", fontsize=8.2, fontweight="bold", color=GREEN, bbox=BOX_GOOD, zorder=6)

        ax_cz.axhline(2.5, color=RED, lw=1.3, linestyle=":", zorder=4)
        ax_cz.text(
            82.5, 2.38,
            f"If seabed is at 2.5 km (< z_crit = {z_crit_m/1e3:.2f} km): ALL blue CZ rays hit bottom -> NO Convergence Zone!",
            ha="center", va="bottom", fontsize=7.9, color=RED, fontweight="bold", bbox=BOX_WHITE, zorder=6,
        )
        ax_cz.axhline(z_crit_m / 1e3, color=GREEN, lw=1.1, linestyle="-.", alpha=0.8)

        ax_cz.set_xlim(0.0, 130.0)
        ax_cz.set_ylim(5.0, 0.0)
        ax_cz.set_xlabel("Horizontal range  R  (km)   [ blue: refracted CZ rays | teal: trapped SOFAR axis rays | grey: steep bottom-bounce rays ]")
        ax_cz.set_ylabel("Depth  z  (km)")
        ax_cz.set_title("A2. Deep-Ocean Ray Regimes from z_own = 200 m (5.0 km Abyssal Plain with Depth Excess)", loc="left", pad=8)

        # ---- Panel B (bottom full width): Why 4-6 kHz Popoto Works at 1.5-12 km While 55 km CZ Sonar Uses < 1.5 kHz ----
        ax_b = fig.add_subplot(gs[1, :])
        _style_ax(ax_b)
        r_km = np.linspace(1.0, 125.0, 1000)
        r_m = r_km * 1e3
        tl_spread_2way = 40.0 * np.log10(r_m)

        a_1k = float(acoustics.absorption_francois_garrison(1000.0, temperature=8.0, salinity=35.0, depth=200.0))
        a_5k = float(acoustics.absorption_francois_garrison(5000.0, temperature=8.0, salinity=35.0, depth=200.0))
        a_15k = float(acoustics.absorption_francois_garrison(15000.0, temperature=8.0, salinity=35.0, depth=200.0))

        cz_bump_2way = -12.0 * np.exp(-0.5 * ((r_km - 58.0) / 2.8) ** 2) - 9.0 * np.exp(-0.5 * ((r_km - 114.0) / 3.5) ** 2)

        tl2_1k = tl_spread_2way + 2.0 * a_1k * r_m + cz_bump_2way
        tl2_5k = tl_spread_2way + 2.0 * a_5k * r_m + cz_bump_2way
        tl2_15k = tl_spread_2way + 2.0 * a_15k * r_m

        ax_b.axvspan(1.5, 12.7, color="#fef08a", alpha=0.45, label="Popoto operating window (1.5–12.7 km)")
        ax_b.axvspan(53.0, 63.0, color="#dcfce7", alpha=0.45, label="1st Convergence Zone (~53–63 km)")
        ax_b.axvspan(107.0, 121.0, color="#dcfce7", alpha=0.30)

        ax_b.plot(r_km, tl2_1k, color=GREEN, lw=2.2, label=f"1 kHz LF CZ sonar (alpha = {a_1k*1e3:.3f} dB/km -> only {2*a_1k*58e3:.1f} dB 2-way absorption @ 58 km!)")
        ax_b.plot(r_km, tl2_5k, color=BLUE, lw=2.4, label=f"5 kHz Popoto band (alpha = {a_5k*1e3:.2f} dB/km -> {2*a_5k*12e3:.1f} dB @ 12 km, {2*a_5k*58e3:.1f} dB @ 58 km!)")
        ax_b.plot(r_km, tl2_15k, color=ROSE, lw=1.8, linestyle="--", label=f"15 kHz medium-freq sonar (alpha = {a_15k*1e3:.2f} dB/km -> {2*a_15k*12e3:.1f} dB 2-way absorption @ 12 km!)")

        ax_b.annotate(
            f"At R = 12 km (5 kHz):\n2-way absorption is just {2*a_5k*12e3:.1f} dB\nwhile 4.8 m array gives a crisp 3.2° beam!",
            xy=(12.0, float(np.interp(12.0, r_km, tl2_5k))), xytext=(16.5, 138.0),
            fontsize=8.2, color=BLUE, bbox=BOX_INFO,
            arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.3),
        )
        ax_b.annotate(
            f"At 1st CZ (58 km):\n5 kHz loses {2*a_5k*58e3:.0f} dB to MgSO4/boric absorption\n({2*(a_5k-a_1k)*58e3:.0f} dB worse than 1 kHz — and a 1 kHz\n3.2° array would have to be 24 m long!)",
            xy=(58.0, float(np.interp(58.0, r_km, tl2_5k))), xytext=(66.5, 198.0),
            fontsize=8.1, color=INK, bbox=BOX_WARN,
            arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.3),
        )

        ax_b.set_xlim(1.0, 125.0)
        ax_b.set_ylim(115.0, 238.0)
        ax_b.invert_yaxis()
        ax_b.set_xlabel("Horizontal range  R  (km)")
        ax_b.set_ylabel("Two-way loss  2*TL(R)  (dB, lower loss UP)")
        ax_b.set_title("B. Two-Way Transmission Loss + Seawater Chemical Absorption (Francois-Garrison): 1 kHz vs 5 kHz vs 15 kHz", loc="left", pad=8)
        ax_b.legend(loc="lower left", fontsize=8.0, framealpha=0.95)

        return _save(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 6: Four Things Almost Everyone Misunderstands About Active Sonar
# ---------------------------------------------------------------------------


def draw_06_non_obvious_gotchas(out_path: Path) -> Path:
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(16.8, 10.6))
        _header(
            fig,
            "6. Four Active-Sonar Gotchas Almost Everyone Misunderstands at First",
            "Why louder transmit power fails in clutter, why LFM breaks on movers, why 0.375 m range cells split hulls, and why SS5 bubbles eat bounces",
        )
        gs = gridspec.GridSpec(
            2, 2, figure=fig, left=0.055, right=0.965, bottom=0.068, top=0.875, hspace=0.38, wspace=0.25
        )

        # ---- Panel A (top left): Noise-Limited vs Reverberation-Limited vs Source Level ----
        ax_a = fig.add_subplot(gs[0, 0])
        _style_ax(ax_a)
        sl_db = np.linspace(180.0, 215.0, 300)
        snr_deep = 14.5 + (sl_db - 197.0)
        snr_noise_shelf = 22.0 + (sl_db - 197.0)
        srr_ceiling = 9.5 * np.ones_like(sl_db)
        snr_total_shelf = -10.0 * np.log10(10.0 ** (-snr_noise_shelf / 10.0) + 10.0 ** (-srr_ceiling / 10.0))

        ax_a.plot(sl_db, snr_deep, color=BLUE, lw=2.2, label="Deep water @ 12 km (noise-limited): +1 dB SNR per +1 dB SL")
        ax_a.plot(sl_db, snr_total_shelf, color=ORANGE, lw=2.4, label="100 m sand shelf (`xl_auv` +5 dB): hits reverberation ceiling!")
        ax_a.axhline(9.5, color=RED, lw=1.1, linestyle="--", label="SRR ceiling (echo AND bottom clutter both scale with SL)")
        ax_a.axvline(197.0, color=SLATE, lw=1.1, linestyle=":")
        ax_a.axvline(203.0, color=GREEN, lw=1.1, linestyle=":")
        ax_a.text(196.6, 19.5, "197 dB\nbaseline", ha="right", fontsize=7.8, color=SLATE, fontweight="bold", bbox=BOX_WHITE)
        ax_a.text(203.4, 13.5, "203 dB\n(SS5 alt)", ha="left", fontsize=7.8, color=GREEN, fontweight="bold", bbox=BOX_GOOD)
        ax_a.text(
            181.2, 23.5,
            "Flashlight-in-fog effect:\n"
            "Doubling power (+3 dB) or quadrupling (+6 dB)\n"
            "makes seabed reverberation +6 dB louder too!\n"
            "Only narrower beams (L) or sharper range\n"
            "cells (B) shrink the sunlit clutter patch.",
            fontsize=7.9, bbox=BOX_WARN,
        )
        ax_a.set_xlim(180.0, 215.0)
        ax_a.set_ylim(0.0, 33.5)
        ax_a.set_xlabel("Projector source level  SL  (dB re 1 uPa @ 1 m rms)")
        ax_a.set_ylabel("Output signal-to-(noise + reverb)  (dB)")
        ax_a.set_title("A. Noise-Limited vs Reverberation-Limited: Why More Power Plateaus", loc="left", pad=8)
        ax_a.legend(loc="lower right", fontsize=7.5, framealpha=0.95)

        # ---- Panel B (top right): Wideband Time-Dilation Doppler: LFM vs HFM (`D-256`) ----
        ax_b = fig.add_subplot(gs[0, 1])
        _style_ax(ax_b)
        r_lfm, db_lfm, loss_lfm, _ = matched_filter_doppler_response("lfm", velocity_m_s=6.0)
        r_hfm, db_hfm, loss_hfm, shift_hfm = matched_filter_doppler_response("hfm", velocity_m_s=6.0)
        r_0, db_0, _, _ = matched_filter_doppler_response("hfm", velocity_m_s=0.0)

        ax_b.plot(r_0, db_0, color=SLATE, lw=1.1, linestyle=":", alpha=0.85, label="Stationary target (v = 0 m/s): 0.0 dB @ 0 m")
        ax_b.plot(r_lfm, db_lfm, color=RED, lw=1.8, label=f"2 s LFM @ v = +6 m/s: peak smeared by -{loss_lfm:.1f} dB!")
        ax_b.plot(r_hfm, db_hfm, color=GREEN, lw=2.2, label=f"2 s HFM @ v = +6 m/s: -{loss_hfm:.2f} dB loss, shifts {shift_hfm:+.1f} m")

        ax_b.text(
            4.5, -6.5,
            "Sound is c = 1500 m/s (200,000x slower than radar!):\n"
            "A 6 m/s target compresses pulse length by 2v/c = 0.8%\n"
            "(16 ms = 32 cycles across B*T = 4000!).\n"
            "* LFM (`f(t)` linear): time stretch mismatches slope!\n"
            "* HFM (`1/f(t)` linear, `D-256`): Doppler-invariant!\n"
            "  Tracker removes `dR = v * f_stop * T / B = 6 s * v`.",
            fontsize=7.6, va="center", bbox=BOX_INFO,
        )
        ax_b.set_xlim(-62.0, 65.0)
        ax_b.set_ylim(-32.0, 3.0)
        ax_b.set_xlabel("Matched-filter apparent range offset  (m)")
        ax_b.set_ylabel("Normalized compressed peak  (dB)")
        ax_b.set_title("B. Why Popoto Transmits Hyperbolic FM (HFM) Instead of Linear FM (LFM)", loc="left", pad=8)
        ax_b.legend(loc="lower right", fontsize=7.5, framealpha=0.95)

        # ---- Panel C (bottom left): Point Target vs Resolved 100 m Hull (`cfar.hull_span_m: 100`, `D-293`) ----
        ax_c = fig.add_subplot(gs[1, 0])
        _style_ax(ax_c)
        r_hull = np.linspace(-25.0, 125.0, 2400)
        dr_h = float(r_hull[1] - r_hull[0])
        rng = np.random.default_rng(7)
        bg = 0.35 * np.abs(rng.standard_normal(r_hull.size) + 1j * rng.standard_normal(r_hull.size))
        hl_pos = [0.0, 22.0, 48.0, 76.0, 100.0]
        env_pow = bg**2
        one_lobe_sum = float(np.sum(np.sinc((r_hull - 50.0) / 0.375) ** 2))
        for hp in hl_pos:
            env_pow += (10.0 ** (18.0 / 10.0)) * (np.sinc((r_hull - hp) / 0.375) ** 2)
        env_db_hull = 10.0 * np.log10(np.maximum(env_pow, 0.05))
        # Multi-scale 100 m hull aggregator (`hull_span_m: 100`, `hull_highlights: 5`): recovers ~ +3.0 dB over single highlight
        win_n = int(round(105.0 / dr_h))
        kernel = np.ones(win_n) / (5.0 * one_lobe_sum)
        agg_pow = (5.0 / math.sqrt(5.0)) * np.convolve(env_pow, kernel, mode="same")
        agg_db = 10.0 * np.log10(np.maximum(agg_pow, 0.08))

        ax_c.plot(r_hull, env_db_hull, color=BLUE, lw=1.15, alpha=0.88, label="0.375 m range cells: +25 dB hull splits into five +18 dB spikes!")
        ax_c.plot(r_hull, agg_db, color=ORANGE, lw=2.2, label="100 m hull CFAR scale (`hull_span_m: 100`): recovers +2.1..+3.4 dB")
        ax_c.axhline(25.0, color=SLATE, lw=1.1, linestyle="--", label="Point-target assumption (+25 dB all in ONE cell)")
        ax_c.text(
            -21.0, 5.2,
            "Over-resolution loss:\n"
            "Because dR = 0.375 m << 100 m ship/sub hull, echo energy\n"
            "spreads across ~267 range cells (`-7 dB` per highlight!).\n"
            "Default `cfar.hull_span_m: 100.0` (`D-293`) pools highlights\n"
            "and stops one hull from splitting into 9 separate tracks.",
            fontsize=7.6, va="center", bbox=BOX_WHITE, zorder=5,
        )
        ax_c.set_xlim(-25.0, 125.0)
        ax_c.set_ylim(-8.0, 30.5)
        ax_c.set_xlabel("Along-beam range across extended target  (m)")
        ax_c.set_ylabel("Effective SNR  (dB re mean noise)")
        ax_c.set_title("C. Why 0.375 m Resolution Splits a 100 m Hull (`cfar.hull_span_m: 100`)", loc="left", pad=8)
        ax_c.legend(loc="upper right", fontsize=7.4, framealpha=0.95)

        # ---- Panel D (bottom right): Sea State Wind Noise & Sub-Surface Bubble Curtain (`SS3` vs `SS5`) ----
        ax_d = fig.add_subplot(gs[1, 1])
        _style_ax(ax_d)
        graz_deg = np.linspace(2.0, 30.0, 200)
        graz_rad = np.radians(graz_deg)
        w_ss2 = acoustics.sea_state_wind_speed(2)  # 4.4 m/s
        w_ss3 = acoustics.sea_state_wind_speed(3)  # 6.9 m/s
        w_ss5 = acoustics.sea_state_wind_speed(5)  # 12.6 m/s

        loss_ss2 = sim_surface.bubble_loss_db(graz_rad, wind_speed=w_ss2, frequency=5000.0)
        loss_ss3 = sim_surface.bubble_loss_db(graz_rad, wind_speed=w_ss3, frequency=5000.0)
        loss_ss5 = sim_surface.bubble_loss_db(graz_rad, wind_speed=w_ss5, frequency=5000.0)

        nl_ss2 = float(sim_noise.wenz_spectrum_db(5000.0, wind_speed=w_ss2))
        nl_ss3 = float(sim_noise.wenz_spectrum_db(5000.0, wind_speed=w_ss3))
        nl_ss5 = float(sim_noise.wenz_spectrum_db(5000.0, wind_speed=w_ss5))

        ax_d.plot(graz_deg, loss_ss2, color=GREEN, lw=1.8, label=f"Sea State 2 ({w_ss2:g} m/s wind): NL0 = {nl_ss2:.1f} dB, < 0.8 dB bounce loss")
        ax_d.plot(graz_deg, loss_ss3, color=BLUE, lw=2.0, label=f"Sea State 3 ({w_ss3:g} m/s wind): NL0 = {nl_ss3:.1f} dB, moderate bubble loss")
        ax_d.plot(graz_deg, loss_ss5, color=RED, lw=2.3, label=f"Sea State 5 ({w_ss5:g} m/s wind): NL0 = {nl_ss5:.1f} dB + heavy bubble curtain!")

        ax_d.text(
            9.2, 16.2,
            "Double penalty in rough seas (5 kHz):\n"
            f"1. Breaking waves raise ambient Wenz noise\n"
            f"   +{nl_ss5 - nl_ss3:.1f} dB from Sea State 3 ({w_ss3:g} m/s)\n"
            f"   to Sea State 5 ({w_ss5:g} m/s).\n"
            "2. Entrained microbubbles (`r_res ~ 650 um` @ 5 kHz)\n"
            "   absorb shallow surface-duct bounces (`(U10/13)^3`),\n"
            "   requiring the `4 s`, `203 dB` `popoto_face_3x32_ss5` build.",
            fontsize=7.8, bbox=BOX_WARN,
        )
        ax_d.set_xlim(2.0, 30.0)
        ax_d.set_ylim(0.0, 32.0)
        ax_d.set_xlabel("Surface grazing angle  theta_g  (deg)")
        ax_d.set_ylabel("Loss per surface bounce @ 5 kHz  (dB)")
        ax_d.set_title("D. Wind Noise & Resonant Bubble Extinction (`sim/surface.py` @ 5 kHz)", loc="left", pad=8)
        ax_d.legend(loc="upper right", fontsize=7.5, framealpha=0.95)

        return _save(fig, out_path)


EXPECTED_PRIMER_PNGS = (
    "01_sound_scales_and_beamforming.png",
    "02_lobes_shading_and_grating.png",
    "03_3d_beams_and_vernier_depth.png",
    "04_sound_velocity_and_refraction.png",
    "05_convergence_zones_and_ocean_regimes.png",
    "06_non_obvious_gotchas.png",
)


def generate_all(out_dir: Path | str | None = None) -> list[Path]:
    out = Path(out_dir) if out_dir is not None else (ROOT / "docs" / "primer")
    out.mkdir(parents=True, exist_ok=True)
    return [
        draw_01_sound_scales_and_beamforming(out / EXPECTED_PRIMER_PNGS[0]),
        draw_02_lobes_shading_and_grating(out / EXPECTED_PRIMER_PNGS[1]),
        draw_03_3d_beams_and_vernier_depth(out / EXPECTED_PRIMER_PNGS[2]),
        draw_04_sound_velocity_and_refraction(out / EXPECTED_PRIMER_PNGS[3]),
        draw_05_convergence_zones_and_ocean_regimes(out / EXPECTED_PRIMER_PNGS[4]),
        draw_06_non_obvious_gotchas(out / EXPECTED_PRIMER_PNGS[5]),
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--out-dir",
        "--out",
        dest="out_dir",
        default=str(ROOT / "docs" / "primer"),
        help="output directory for primer PNG figures (default: docs/primer)",
    )
    args = ap.parse_args(argv)
    for p in generate_all(args.out_dir):
        print(f"wrote {p} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
