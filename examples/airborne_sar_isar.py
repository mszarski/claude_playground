#!/usr/bin/env python3
"""End-to-end Airborne Linear Stripmap SAR (imSAR) & Linear Translational ISAR in ~50 lines."""
from __future__ import annotations

import argparse
import numpy as np
from gpusonar.airborne_sar import (
    isar_to_sar_records, make_imsar_sonar, rcs_to_target_amplitude,
    simulate_sar_pulse, simulate_stripmap_sar, target_body_grid, tropospheric_light_speed,
)
from gpusonar.recon.sas import sas_image
from gpusonar.sim.scene import Scene
from gpusonar.sim.simulator import make_pose


def main(out_png: str | None = None) -> dict:
    c = tropospheric_light_speed(temp_c=15.0, pressure_hpa=1013.25, rel_humidity_pct=50.0)
    amp = rcs_to_target_amplitude(rcs_m2=1.0)

    # 1. Airborne X-band Stripmap SAR (9.6 GHz, 150 MHz LFM, straight 40 m line at 40 m/s, H=200 m)
    sar = make_imsar_sonar(f_center_hz=9.6e9, bandwidth_hz=150.0e6, swath_slant_range_m=(335.0, 385.0),
                           beamwidth_az_deg=3.5, depression_deg=34.0, light_speed_m_s=c)
    sar_pts_gt = np.array([[-2.5, 294.0, 0.0], [0.0, 294.0, 0.0], [2.5, 294.0, 0.0],
                           [0.0, 297.5, 0.0], [0.0, 301.0, 0.0]])
    sar_pings = simulate_stripmap_sar(sar, Scene().add_points(sar_pts_gt, amplitude=amp),
                                      track_length_m=40.0, altitude_m=200.0, speed_m_s=40.0, prf_hz=215.0)
    sx, sy, s_grid = target_body_grid((-4.0, 4.0), (291.5, 303.5), (0.10, 0.20))
    img_sar = np.abs(sas_image(sar_pings, s_grid))

    # 2. Linear Inverse SAR (ISAR): fixed radar watching a 5-point target fly a straight line at 15 m/s
    isar = make_imsar_sonar(f_center_hz=9.6e9, bandwidth_hz=150.0e6, swath_slant_range_m=(295.0, 345.0),
                            beamwidth_az_deg=3.8, depression_deg=18.5, light_speed_m_s=c)
    body_gt = np.array([[4.5, 0.0, 0.0], [0.0, 0.0, 0.0], [-4.0, 0.0, 0.0],
                        [-0.5, -3.2, 0.0], [-0.5, 3.2, 0.0]])
    p0, v_tgt = np.array([-13.5, 0.0, 0.0]), np.array([15.0, 0.0, 0.0])
    mov_scene = Scene().add_points(p0 + body_gt, amplitude=amp, velocity=tuple(v_tgt))
    radar_pose = make_pose(position=(0.0, -300.0, -100.0))
    isar_raw = [simulate_sar_pulse(isar, radar_pose, mov_scene, sequence=k, ping_time_s=float(t))
                for k, t in enumerate(np.linspace(0.0, 1.8, 135))]
    ix, iy, i_grid = target_body_grid((-6.0, 6.0), (-5.0, 5.0), (0.10, 0.20))
    img_isar = np.abs(sas_image(isar_to_sar_records(isar_raw, target_origin=p0, target_velocity=v_tgt), i_grid))

    snr_sar = 20.0 * np.log10(img_sar.max() / np.median(img_sar))
    snr_isar = 20.0 * np.log10(img_isar.max() / np.median(img_isar))
    print(f"Stripmap imSAR (9.6 GHz, {len(sar_pings)} pulses, {sar_pings[0].samples.n_samples} samp/pulse): peak/median = {snr_sar:.1f} dB")
    print(f"Linear ISAR    (9.6 GHz, {len(isar_raw)} pulses, v_tgt=15 m/s):             peak/median = {snr_isar:.1f} dB")
    if out_png:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)
        for ax, im, x, y, gt, title, xl, yl in [
            (axes[0], img_sar, sy, sx, sar_pts_gt[:, [1, 0]], f"Airborne Stripmap imSAR (9.6 GHz, 150 MHz, {snr_sar:.1f} dB)", "Ground range y (m)", "Along-track x (m)"),
            (axes[1], img_isar, iy, ix, body_gt[:, [1, 0]], f"Linear Translational ISAR (v = 15 m/s, {snr_isar:.1f} dB)", "Target cross-track y_body (m)", "Target along-track x_body (m)"),
        ]:
            db = 20.0 * np.log10(np.maximum(im / im.max(), 1e-4))
            m = ax.imshow(db, origin="lower", aspect="auto", extent=[x[0], x[-1], y[0], y[-1]], cmap="inferno", vmin=-35.0, vmax=0.0, interpolation="bilinear")
            ax.scatter(gt[:, 0], gt[:, 1], s=55, facecolors="none", edgecolors="cyan", linewidths=1.3, label="True scatterers")
            ax.set(title=title, xlabel=xl, ylabel=yl); ax.legend(loc="upper right", fontsize=8)
        fig.colorbar(m, ax=axes, label="Normalized magnitude (dB)", shrink=0.9)
        fig.savefig(out_png, dpi=140); plt.close(fig)
    return {"snr_sar_db": float(snr_sar), "snr_isar_db": float(snr_isar)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="Optional output PNG path")
    main(ap.parse_args().out)
