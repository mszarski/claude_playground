"""Tests for airborne X/Ku-band linear stripmap SAR (`imSAR`) and linear inverse SAR (`ISAR`)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

from gpusonar import _gpusonar as core
from gpusonar.airborne_sar import (
    C0_VACUUM_M_S,
    airborne_stripmap_grid,
    isar_to_sar_records,
    make_imsar_sonar,
    nyquist_prf_hz,
    radio_refractivity_n_units,
    rcs_to_target_amplitude,
    rotation_matrix_to_rpy,
    simulate_sar_pulse,
    simulate_stripmap_sar,
    target_body_grid,
    tropospheric_light_speed,
)
from gpusonar.recon.sas import sas_image
from gpusonar.sim.mesh_targets import TriangleMesh
from gpusonar.sim.scene import Scene
from gpusonar.sim.simulator import make_pose, simulate_ping
from gpusonar.sim.targets import MeshTarget

REPO_ROOT = Path(__file__).resolve().parents[2]


def _fwhm_1d(axis: np.ndarray, complex_cut: np.ndarray) -> float:
    mag = np.abs(complex_cut)
    mag = mag / mag.max()
    half = float(np.sqrt(0.5))
    above = np.nonzero(mag >= half)[0]
    assert len(above) >= 2 and above[0] > 0 and above[-1] < len(mag) - 1
    i0, i1 = int(above[0]), int(above[-1])
    x0 = float(np.interp(half, [mag[i0 - 1], mag[i0]], [axis[i0 - 1], axis[i0]]))
    x1 = float(np.interp(half, [mag[i1 + 1], mag[i1]], [axis[i1 + 1], axis[i1]]))
    return x1 - x0


def test_itu_p453_refractivity_and_seawater_absorption_trap():
    """ITU-R P.453-14 radio refractivity + guard against seawater MgSO4/viscous absorption at 9.6 GHz."""
    assert C0_VACUUM_M_S == 299_792_458.0
    # Dry air (RH = 0%): N_dry = 77.6 * P / T exact (ITU-R P.453-14 Eq. 3).
    n_dry = radio_refractivity_n_units(temp_c=15.0, pressure_hpa=1013.25, rel_humidity_pct=0.0)
    assert n_dry == pytest.approx(77.6 * 1013.25 / 288.15, rel=1e-12)
    # Standard moist sea-level air (15 C, 1013.25 hPa, 50% RH): N ~ 311.4 N-units, c ~ 299,699,128 m/s.
    n_std = radio_refractivity_n_units(temp_c=15.0, pressure_hpa=1013.25, rel_humidity_pct=50.0)
    assert 310.0 < n_std < 313.0
    c_air = tropospheric_light_speed(temp_c=15.0, pressure_hpa=1013.25, rel_humidity_pct=50.0)
    assert c_air == pytest.approx(C0_VACUUM_M_S / (1.0 + 1.0e-6 * n_std), rel=1e-15)
    assert C0_VACUUM_M_S - 1.2e5 < c_air < C0_VACUUM_M_S - 8.0e4
    # Sub-zero ice branch (ITU-R P.453-14 Eq. 9 ice coefficients).
    c_cold = tropospheric_light_speed(temp_c=-15.0, pressure_hpa=700.0, rel_humidity_pct=40.0)
    assert c_air < c_cold < C0_VACUUM_M_S

    # Physics trap check: underwater Francois-Garrison absorption at 9.6 GHz wipes out echoes,
    # whereas simulate_sar_pulse forces absorption_model="none" and supports clear-air dB/km loss.
    sonar = make_imsar_sonar(f_center_hz=9.6e9, bandwidth_hz=100.0e6, swath_slant_range_m=(980.0, 1020.0),
                             depression_deg=0.0, light_speed_m_s=c_air)
    scene = Scene().add_points([[0.0, 1000.0, 0.0]], amplitude=rcs_to_target_amplitude(rcs_dbsm=10.0))
    pose = make_pose(position=(0.0, 0.0, 0.0))
    rec_water = simulate_ping(sonar, pose, scene, environment={"sound_speed": c_air},
                              absorption_model="francois_garrison", adc=False)
    assert float(np.max(np.abs(rec_water.samples.array))) == 0.0

    rec_air = simulate_sar_pulse(sonar, pose, scene, light_speed_m_s=c_air)
    peak_lossless = float(np.max(np.abs(rec_air.samples.array)))
    assert peak_lossless > 0.0
    rec_gas = simulate_sar_pulse(sonar, pose, scene, light_speed_m_s=c_air, clear_air_loss_db_per_km=0.014)
    peak_gas = float(np.max(np.abs(rec_gas.samples.array)))
    # Two-way path at 1.0 km is ~2.0 km -> -0.028 dB.
    loss_db = -20.0 * np.log10(peak_gas / peak_lossless)
    assert loss_db == pytest.approx(0.028, abs=0.002)


def test_airborne_xband_stripmap_psf_and_constellation():
    """9.6 GHz / 150 MHz airborne stripmap SAR PSF (-3 dB widths) and 3-point L-constellation."""
    c = tropospheric_light_speed()
    fc = 9.6e9
    bw = 150.0e6
    lam = c / fc
    dep_deg = 30.0
    dep = np.radians(dep_deg)
    bw_az_deg = 6.0
    fov_factor = 1.13
    alt_m = 200.0
    y0 = alt_m / float(np.tan(dep))  # 346.41 m ground range -> 400.0 m slant range

    sonar = make_imsar_sonar(
        f_center_hz=fc,
        bandwidth_hz=bw,
        swath_slant_range_m=(380.0, 425.0),
        beamwidth_az_deg=bw_az_deg,
        depression_deg=dep_deg,
        light_speed_m_s=c,
    )
    # 1. Single-point PSF verification in slant range, ground range, and along-track.
    psf_pings = simulate_stripmap_sar(
        sonar,
        Scene().add_points([[0.0, y0, 0.0]], amplitude=1.0),
        track_length_m=56.0,
        altitude_m=alt_m,
        speed_m_s=40.0,
        prf_hz=380.0,
        spreading=False,
    )
    assert psf_pings[0].samples.n_samples < 650

    ax_x = np.linspace(-0.7, 0.7, 281)
    pts_x = np.column_stack([ax_x, np.full_like(ax_x, y0), np.zeros_like(ax_x)])[:, None, :]
    cut_x = sas_image([r.copy() for r in psf_pings], pts_x, fov_factor=fov_factor)[:, 0]

    ax_r = np.linspace(-2.5, 2.5, 251)
    u_slant = np.array([0.0, np.cos(dep), np.sin(dep)])
    pts_r = (np.array([0.0, y0, 0.0]) + ax_r[:, None] * u_slant)[:, None, :]
    cut_r = sas_image([r.copy() for r in psf_pings], pts_r, fov_factor=fov_factor)[:, 0]

    dtheta = fov_factor * np.radians(bw_az_deg)
    theo_r = 0.886 * c / (2.0 * bw)
    theo_x = 0.886 * lam / (2.0 * dtheta)
    meas_r = _fwhm_1d(ax_r, cut_r)
    meas_x = _fwhm_1d(ax_x, cut_x)
    assert meas_r == pytest.approx(theo_r, rel=0.08)
    assert meas_x == pytest.approx(theo_x, rel=0.22)

    # 2. 3-point L-constellation localized within <= 1 pixel on a 2-D ground-plane grid, SNR > 25 dB.
    l_pts = np.array([
        [-1.8, y0 - 2.4, 0.0],
        [-1.8, y0 + 2.4, 0.0],
        [+2.1, y0 - 2.4, 0.0],
    ])
    l_pings = simulate_stripmap_sar(
        sonar,
        Scene().add_points(l_pts, amplitude=rcs_to_target_amplitude(rcs_m2=1.0)),
        track_length_m=62.0,
        altitude_m=alt_m,
        speed_m_s=40.0,
        prf_hz=360.0,
    )
    grid = airborne_stripmap_grid(l_pings, (y0 - 4.5, y0 + 4.5), (0.06, 0.12), plane_z=0.0, fov_factor=fov_factor)
    gx = grid.points[:, 0, 0]
    gy = grid.points[0, :, 1]
    img = np.abs(sas_image(l_pings, grid.points, fov_factor=fov_factor))
    snr_db = 20.0 * np.log10(img.max() / np.median(img))
    assert snr_db > 25.0

    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    dx, dy = float(gx[1] - gx[0]), float(gy[1] - gy[0])
    for pt in l_pts:
        local = np.where((np.abs(xx - pt[0]) < 0.6) & (np.abs(yy - pt[1]) < 0.8), img, 0.0)
        ix, iy = np.unravel_index(np.argmax(local), local.shape)
        assert abs(gx[ix] - pt[0]) <= dx + 1e-9
        assert abs(gy[iy] - pt[1]) <= dy + 1e-9


def test_10ghz_millimetre_carrier_phase_and_insar_baseline():
    """At 10 GHz and R = 1000 m (~66,733 cycles), a lambda/8 = 3.75 mm range step rotates phase by 90 deg."""
    c = tropospheric_light_speed()
    fc = 10.0e9
    lam = c / fc
    alt_m = 500.0
    dep_deg = 30.0
    dep = np.radians(dep_deg)
    y0 = alt_m / float(np.tan(dep))  # 866.025 m -> exact R0 = 1000.0 m slant range!
    p_base = np.array([0.0, y0, 0.0])
    r_slant = float(np.hypot(y0, alt_m))
    assert r_slant == pytest.approx(1000.0, rel=1e-12)

    sonar = make_imsar_sonar(
        f_center_hz=fc,
        bandwidth_hz=150.0e6,
        swath_slant_range_m=(985.0, 1015.0),
        beamwidth_az_deg=3.0,
        depression_deg=dep_deg,
        n_rx=2,
        interferometric_baseline_m=0.12,
        light_speed_m_s=c,
    )
    u_slant = np.array([0.0, np.cos(dep), np.sin(dep)])
    dr = lam / 8.0  # 3.746 mm
    pings_ref = simulate_stripmap_sar(
        sonar,
        Scene().add_points([p_base], amplitude=1.0),
        track_length_m=64.0,
        altitude_m=alt_m,
        speed_m_s=45.0,
        prf_hz=260.0,
        spreading=False,
    )
    pings_shift = simulate_stripmap_sar(
        sonar,
        Scene().add_points([p_base + dr * u_slant], amplitude=1.0),
        track_length_m=64.0,
        altitude_m=alt_m,
        speed_m_s=45.0,
        prf_hz=260.0,
        spreading=False,
    )
    focus_pt = p_base.reshape(1, 1, 3)
    z0 = sas_image(pings_ref, focus_pt)[0, 0]
    z1 = sas_image(pings_shift, focus_pt)[0, 0]
    # In exp(+i*omega*t), increasing two-way delay by 2*(lambda/8)/c = 1/(4*fc) shifts echo phase by -pi/2 (-90 deg).
    dphi_deg = float(np.degrees(np.angle(z1 * np.conj(z0))))
    assert dphi_deg == pytest.approx(-90.0, abs=1.5)


def test_linear_isar_duality_and_pose_inversion():
    """Stationary radar + 4-scatterer target moving at 20 m/s focuses identically to stripmap SAR."""
    # Round-trip SO(3) <-> RPY check including near gimbal lock.
    for rpy in [(0.2, -0.35, 1.1), (-0.4, 0.5 * np.pi - 1e-7, -0.8), (0.0, -0.5 * np.pi, 0.6)]:
        r_mat = np.asarray(core.rotation_ned(*rpy), dtype=float)
        rpy_rec = rotation_matrix_to_rpy(r_mat)
        assert np.allclose(np.asarray(core.rotation_ned(*rpy_rec)), r_mat, atol=1e-11)

    c = tropospheric_light_speed()
    isar = make_imsar_sonar(
        f_center_hz=9.6e9,
        bandwidth_hz=150.0e6,
        swath_slant_range_m=(290.0, 345.0),
        beamwidth_az_deg=5.0,
        depression_deg=18.5,
        light_speed_m_s=c,
    )
    body_pts = np.array([
        [-4.0,  0.0, 0.0],
        [ 0.0, -2.4, 0.0],
        [ 0.0, +2.4, 0.0],
        [+4.5,  0.0, 0.0],
    ])
    v_tgt = np.array([20.0, 0.0, 0.0])
    p0 = np.array([-18.0, 0.0, 0.0])
    radar_pos = np.array([0.0, -300.0, -100.0])
    radar_pose = make_pose(position=radar_pos)

    times = np.linspace(0.0, 1.8, 199)
    mov_scene = Scene().add_points(p0 + body_pts, amplitude=1.0, velocity=tuple(v_tgt))
    isar_pings = [
        simulate_sar_pulse(isar, radar_pose, mov_scene, sequence=i, ping_time_s=float(t), spreading=False)
        for i, t in enumerate(times)
    ]
    inv_pings = isar_to_sar_records(isar_pings, target_origin=p0, target_velocity=v_tgt)

    # Equivalent stripmap SAR pass: static target at origin, radar flying at -v_tgt from radar_pos - p0.
    static_scene = Scene().add_points(body_pts, amplitude=1.0)
    stripmap_pings = [
        simulate_sar_pulse(
            isar,
            make_pose(position=radar_pos - (p0 + v_tgt * float(t)), velocity=tuple(-v_tgt)),
            static_scene,
            sequence=i,
            ping_time_s=float(t),
            spreading=False,
        )
        for i, t in enumerate(times)
    ]

    gx, gy, grid = target_body_grid((-6.0, 6.5), (-4.2, 4.2), (0.07, 0.12))
    img_isar = sas_image(inv_pings, grid)
    img_sar = sas_image(stripmap_pings, grid)

    # Normalized complex correlation > 0.999 and all 4 scatterers localized within 1 pixel.
    corr = float(np.abs(np.vdot(img_sar, img_isar)) / (np.linalg.norm(img_sar) * np.linalg.norm(img_isar)))
    assert corr > 0.999
    mag = np.abs(img_isar)
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    dx, dy = float(gx[1] - gx[0]), float(gy[1] - gy[0])
    for bp in body_pts:
        sub = np.where((np.abs(xx - bp[0]) < 0.7) & (np.abs(yy - bp[1]) < 0.8), mag, 0.0)
        ix, iy = np.unravel_index(np.argmax(sub), sub.shape)
        assert abs(gx[ix] - bp[0]) <= dx + 1e-9
        assert abs(gy[iy] - bp[1]) <= dy + 1e-9


def test_xband_mesh_trihedral_corner_reflector():
    """3-bounce SBR calibration trihedral (`MeshTarget`) focuses at its exact apex in X-band SAR."""
    c = tropospheric_light_speed()
    dep = np.radians(30.0)
    alt_m = 150.0
    y0 = alt_m / float(np.tan(dep))  # 259.81 m -> R = 300 m
    apex = (0.0, y0, 0.0)
    to_radar = (0.0, -float(np.cos(dep)), -float(np.sin(dep)))
    tri = TriangleMesh.trihedral(0.25, boresight=to_radar, apex=apex)
    scene = Scene().add_target(MeshTarget(tri, sbr_bounces=3, sbr_subdivisions=2, cast_shadow=False), occlude=False)

    sonar = make_imsar_sonar(
        f_center_hz=9.6e9,
        bandwidth_hz=150.0e6,
        swath_slant_range_m=(285.0, 315.0),
        beamwidth_az_deg=4.0,
        depression_deg=30.0,
        light_speed_m_s=c,
    )
    pings = simulate_stripmap_sar(sonar, scene, track_length_m=30.0, altitude_m=alt_m, speed_m_s=40.0, prf_hz=260.0)
    gx, gy, grid = target_body_grid((-1.5, 1.5), (y0 - 2.5, y0 + 2.5), (0.06, 0.12))
    mag = np.abs(sas_image(pings, grid))
    ix, iy = np.unravel_index(np.argmax(mag), mag.shape)
    assert abs(gx[ix] - 0.0) <= 0.12
    assert abs(gy[iy] - y0) <= 0.25
    assert 20.0 * np.log10(mag.max() / np.median(mag)) > 25.0


def test_example_cli_runs_fast_and_writes_png(tmp_path):
    """`examples/airborne_sar_isar.py --out <png>` exits 0 in < 8 s and writes a valid PNG."""
    out_png = tmp_path / "sar_isar.png"
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "python"), OMP_NUM_THREADS="1")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples" / "airborne_sar_isar.py"), "--out", str(out_png)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, proc.stderr
    assert elapsed < 5.0, f"CLI took {elapsed:.2f} s"
    assert "Stripmap imSAR" in proc.stdout and "Linear ISAR" in proc.stdout
    data = out_png.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 10_000
    assert nyquist_prf_hz(40.0, 0.031, np.radians(5.0)) > 200.0
