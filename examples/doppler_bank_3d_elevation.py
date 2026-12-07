#!/usr/bin/env python3
"""Fast-closing LFM contact on a 3-row stacked flank array: winning-hypothesis 3-D elevation, SBL bearing, and sidelobe veto."""
from __future__ import annotations

import argparse
import numpy as np

import gpusonar as gs
from gpusonar import elevation, recon
from gpusonar.live import LiveChain
from gpusonar.sim import Scene, make_pose, simulate_ping
from gpusonar.sonar import SonarModel


def main(out_png: str | None = None) -> dict:
    c = 1500.0
    sonar = SonarModel.load(
        "flank_32",
        {
            "array": {
                "layout": "stacked_lines",
                "count": 32,
                "pitch": 0.12,
                "rows": [{"up": -0.35}, {"up": 0.0}, {"up": 0.25}],
            },
            "transmit": {
                "waveform": {
                    "type": "lfm",
                    "f_start": 6.0e+3,
                    "f_stop": 10.0e+3,
                    "duration": 1.0,
                    "window_alpha": 0.05,
                }
            },
            "receive": {"kind": "baseband", "sample_rate": 8.0e+3, "gain_db": 43.0, "window": {"range": [780.0, 1700.0]}},
        },
    )

    own_pose = make_pose(position=(0.0, 0.0, 60.0), velocity=(0.0, 0.0, 0.0))
    # Fast-closing submerged contact at 880 m forward, 135 m depth, closing at 8.0 m/s (B T |v_r| / c = 21.3).
    b_sub = np.radians(4.5)
    r_sub, z_sub, vr_sub = 880.0, 135.0, -8.0
    p_sub = (r_sub * np.sin(b_sub), r_sub * np.cos(b_sub), z_sub)
    v_sub = (vr_sub * np.sin(b_sub), vr_sub * np.cos(b_sub), 0.0)
    scene = Scene().add_points([p_sub], target_strength_db=17.5, velocity=v_sub)
    raw = simulate_ping(
        sonar, own_pose, scene,
        environment={"sound_speed": c, "water_depth": 220.0},
        noise_rms=2.0e-4, rng=np.random.default_rng(7),
    )

    # 1. Baseline without Doppler bank (0 m/s unstretched replica across rows): >15 dB LFM mismatch loss.
    base_cfg = {
        "engine": "cpp",
        "backend": "host",
        "beamformer": "backprojection",
        "bearings_deg": [-28.0, 28.0, 1.0],
        "range_cell_m": 2.0,
        "min_snr_db": 15.0,
        "range_doppler": "ownship",
        "cfar": {"guard_m": 10.0, "train_m": 30.0},
        "elevation": {"sector_deg": [-25.0, 25.0, 0.25], "depth": True, "water_depth": 220.0, "gradient_sigma_per_s": 0.0},
    }
    with LiveChain(base_cfg) as ch_zero:
        rep_zero = ch_zero.process(raw.copy())

    # Unstretched 0 m/s elevation check at the coupled range.
    rec0 = raw.copy()
    recon.prepare([rec0], backend=gs.core.Backend.Host)
    rows = elevation.find_rows(rec0)
    est0 = elevation.estimate(
        rec0, rows, elevation.row_records(rec0, rows), [(852.0, b_sub, 851.0)], [1.0e-6],
        elevation.array_frame(rec0, rows, "starboard"),
        dict(elevation.DEFAULTS, **base_cfg["elevation"]),
        noise_weight=sum(elevation.weight_power(len(r), "hann") for r in rows),
        range_cell=2.0, backend=gs.core.Backend.Host,
    )[0]
    depth_zero = float(60.0 - 852.0 * est0.sin_elevation) if np.isfinite(est0.sin_elevation) else float("nan")

    # 2. Sweep bank WITHOUT sidelobe prominence guard: cross-Doppler sidelobe skirt produces ghost detections.
    bank_noveto_cfg = dict(
        base_cfg,
        doppler={"mode": "sweep_bank", "max_range_rate_m_s": 9.0, "step_m_s": 1.0, "combine": "cfar", "batched": "on",
                 "report": True, "sidelobe_veto_db": False},
    )
    with LiveChain(bank_noveto_cfg) as ch_noveto:
        rep_noveto = ch_noveto.process(raw.copy())

    # 3. Sweep bank WITH default winning-hypothesis 3-D elevation + SBL DOA + sidelobe prominence guard.
    bank_py_cfg = dict(
        base_cfg, engine="python",
        doppler={"mode": "sweep_bank", "max_range_rate_m_s": 9.0, "step_m_s": 1.0, "combine": "cfar", "batched": "on", "report": True},
    )
    bank_sbl_cfg = dict(
        base_cfg, engine="cpp", doa="sbl",
        sbl={"grid_step_deg": 0.2, "max_sources": 4, "min_snr_db": 5.0, "dynamic_range_db": 18.0, "min_contrast_db": 4.0},
        doppler={"mode": "sweep_bank", "max_range_rate_m_s": 9.0, "step_m_s": 1.0, "combine": "cfar", "batched": "on", "report": True},
    )
    with LiveChain(bank_py_cfg) as ch_py:
        rep_py = ch_py.process(raw.copy())
        power_map = ch_py.last["power"]
        map_ranges = ch_py.last["ranges"]
        map_bearings_deg = np.degrees(ch_py.bearings)
    with LiveChain(bank_sbl_cfg) as ch_sbl:
        rep_sbl = ch_sbl.process(raw.copy())

    d_py = rep_py["detections"][0]
    d_sbl = rep_sbl["detections"][0]
    zero_snr = rep_zero["detections"][0]["snr_db"] if rep_zero["detections"] else float("nan")

    print(f"True contact:       range={np.hypot(r_sub, z_sub - 60.0):.1f} m, bearing={np.degrees(b_sub):.2f} deg, "
          f"v_r={vr_sub:.2f} m/s, depth={z_sub:.1f} m")
    print(f"0 m/s replica:      detections={len(rep_zero['detections'])}, snr={zero_snr:.1f} dB, "
          f"0-Doppler row quality={est0.quality:.2f}, depth={depth_zero:.1f} m")
    print(f"Bank (veto off):    detections={len(rep_noveto['detections'])} (includes Fresnel chirp skirt ghost)")
    print(f"Bank (Python 3-D):  detections={len(rep_py['detections'])}, snr={d_py['snr_db']:.1f} dB, "
          f"v_r={d_py['range_rate_m_s']:.2f} m/s, bearing={d_py['bearing_deg']:.2f} deg, "
          f"depth={d_py['depth_m']:.2f} m (q={d_py['elevation_quality']:.2f})")
    print(f"Bank (C++ SBL 3-D): detections={len(rep_sbl['detections'])}, snr={d_sbl['snr_db']:.1f} dB, "
          f"v_r={d_sbl['range_rate_m_s']:.2f} m/s, SBL bearing={d_sbl['bearing_deg']:.2f} deg, "
          f"depth={d_sbl['depth_m']:.2f} m (q={d_sbl['elevation_quality']:.2f})")

    if out_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 1, figsize=(7.5, 4.6), constrained_layout=True)
        db = 10.0 * np.log10(np.maximum(power_map / np.maximum(power_map.max(), 1e-30), 1e-5))
        im = ax.imshow(
            db, origin="lower", aspect="auto",
            extent=[map_ranges[0], map_ranges[-1], map_bearings_deg[0], map_bearings_deg[-1]],
            cmap="inferno", vmin=-40.0, vmax=0.0,
        )
        ax.scatter([d_sbl["range_m"]], [d_sbl["bearing_deg"]], s=90, facecolors="none", edgecolors="cyan", linewidths=1.8,
                   label=f"3-D SBL + Bank: z={d_sbl['depth_m']:.1f} m, v_r={d_sbl['range_rate_m_s']:.2f} m/s")
        ax.set(
            title="3-Row Flank Sweep Bank (v_r = -8.0 m/s, 1 s 6-8 kHz LFM)",
            xlabel="Range (m)",
            ylabel="Bearing (deg)",
        )
        ax.legend(loc="upper right", fontsize=8.5)
        fig.colorbar(im, ax=ax, label="Normalized combined power (dB)")
        fig.savefig(out_png, dpi=140)
        plt.close(fig)

    return {
        "zero_detections": len(rep_zero["detections"]),
        "noveto_detections": len(rep_noveto["detections"]),
        "python_3d": d_py,
        "cpp_sbl_3d": d_sbl,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="Optional output PNG path")
    main(ap.parse_args().out)
