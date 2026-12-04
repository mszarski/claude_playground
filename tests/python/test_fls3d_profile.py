"""sonar-cto5: the sound-speed profile correction in the 3-D FLS imaging (`fls3d.image_fls3d`, opt-in).

The 16 x 64 planar `fls_330k_3d` measures elevation, so each voxel has its own depth and the correction needs no
assumed depth (the line array's `recon.fan_image` needs `image_depth=`). Oracles: the exact per-element solve
(tests/python/reference_bp.py `exact_delay_profile`, the refracted tier's NumPy solver) for the kernel's delays on this
array; the isovelocity limit (today's volume); the isovelocity twin's peak for the thermocline scene's targets.
Tolerances are set from the measured values stated beside each (docs/tasks/FLS_REFRACTION.md, "An FLS that measures
elevation")."""

import copy
import warnings

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import fls3d, recon
from gpusonar.config import load_scenario_config
from gpusonar.sim import refraction as rf
from gpusonar.sim.simulator import run_scenario

import reference_bp

H = gs.core.Backend.Host
SCENE = "fls_330k_3d_thermocline"
PROFILE = {"depth_m": [0.0, 18.0, 25.0, 60.0], "speed_m_s": [1512.0, 1512.3, 1497.3, 1497.0], "water_depth_m": 60.0}


def _records(name, labels=None):
    """The scene's spheres as 0 dB points, one ping, no noise or ADC (tools/fls_refraction_measure.py's set-up)."""
    cfg = copy.deepcopy(load_scenario_config(name, None, expand=False))
    cfg["scene"] = [{"type": "points", "label": i["label"], "positions": [list(i["centre"])], "target_strength_db": 0.0}
                    for i in cfg["scene"] if labels is None or i["label"] in labels]
    cfg["reverberation"] = []
    cfg["receiver"] = {"adc": False}
    cfg["pings"] = dict(cfg["pings"], count=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_scenario(cfg).records


def _centre(label):
    cfg = load_scenario_config(SCENE, None, expand=False)
    return next(i["centre"] for i in cfg["scene"] if i["label"] == label)


def _grid(centre, sonar, half_r=0.3, half_b=1.0, half_e=4.0, step_e=0.2, step_r=0.01):
    d = np.asarray(centre, dtype=float) - sonar
    r = float(np.linalg.norm(d))
    b = float(np.degrees(np.arctan2(d[1], d[0])))
    e = float(np.degrees(np.arcsin(d[2] / r)))
    return (np.arange(r - half_r, r + half_r, step_r), np.arange(b - half_b, b + half_b, 0.1),
            np.arange(e - half_e, e + half_e, step_e))


def _parabola(axis, prof):
    k = int(np.argmax(prof))
    if k == 0 or k == len(prof) - 1:
        return float(axis[k])
    a, b, c = np.log(prof[k - 1:k + 2])
    return float(axis[k] + 0.5 * (a - c) / (a - 2.0 * b + c) * (axis[1] - axis[0]))


def _peak(vol):
    """(slant range, bearing, elevation, depth) of the peak, each from the volume's maximum over the other two axes,
    refined by a parabola on log power. The vertical beam is wide (the peak is 0.2 dB down 1 degree off), so the
    elevation is read from the maximum over range of each elevation slice, on a range grid fine enough (2.5 mm against
    the 1.9 cm resolution) that the range sampling does not move it: through a profile the matched range changes with
    elevation, and a coarse grid's loss at it (up to 0.3 dB at 1 cm) shifted the elevation peak by 0.4 degree (measured)."""
    p = vol.power
    r = _parabola(vol.ranges_m, p.max(axis=(0, 1)))
    b = _parabola(vol.bearings_deg, p.max(axis=(0, 2)))
    e = _parabola(vol.elevations_deg, p.max(axis=(1, 2)))
    return r, b, e, float(vol.origin[2] + r * np.sin(np.radians(e))), float(p.max())


def test_without_the_option_the_volume_is_unchanged():
    """No profile: `sound_speed_profile=None` and an absent argument are the same call, and both equal the session
    called without a `refraction` argument at all (what image_fls3d did before the option): bit for bit."""
    rec = _records(SCENE + "_iso", ["below_thermocline"])
    sonar = np.asarray(rec[0].rx_positions()).mean(axis=0)
    grid = _grid(_centre("below_thermocline"), sonar, 0.05, 0.3, 1.0)
    a = fls3d.image_fls3d(rec, *grid).volume
    b = fls3d.image_fls3d(rec, *grid, sound_speed_profile=None).volume
    assert np.array_equal(a, b)
    recs = [r.copy() for r in rec]
    recon.fls.prepare(recs, compress=True, window="none", backend=H)
    pts = fls3d.spherical_fan_points(*fls3d._sonar_origin_and_heading(recs[0]), grid[0], np.radians(grid[1]),
                                     np.radians(grid[2]))
    w = [fls3d._planar_aperture_weights(r) for r in recs]
    s = gs.core.BackprojectSession(recs, weights=w, backend=H)
    c = np.stack([np.asarray(s.backproject(pts[k].reshape(-1, 3), interp="linear", stop_and_hop=True, backend=H),
                             dtype=np.complex64).reshape(len(grid[1]), len(grid[0])) for k in range(len(grid[2]))])
    assert np.array_equal(a, c)


def test_separable_method_refuses_the_profile():
    rec = _records(SCENE + "_iso", ["below_thermocline"])
    with pytest.raises(ValueError, match="separable"):
        fls3d.image_fls3d(rec, [100.0], [0.0], [0.0], method="separable", sound_speed_profile=PROFILE)


def test_kernel_delays_on_the_planar_array_against_the_exact_solve():
    """core.debug_delays with the profile (the kernel's reference delay through the tables, the element differentials
    on the curved arrival direction) against the exact solve for each element, on elements spanning all 16 rows and
    the 64 columns of fls_330k_3d (the vertical differential is what measures elevation). Held: worst under 2e-8 s
    (D-06's 1 degree at 120 kHz is 2.3e-8 s; at 330 kHz 1 degree is 8.4e-9 s: measured worst stated in the print)."""
    rec = _records(SCENE, ["below_thermocline"])
    recon.prepare(rec, backend=H)
    rng = np.random.default_rng(7)
    pts = np.column_stack([rng.uniform(40.0, 130.0, 12), rng.uniform(-20.0, 20.0, 12), rng.uniform(10.0, 50.0, 12)])
    tab = recon.profile.table_for(rec, pts, PROFILE)
    pos, _ = gs.core.debug_delays(rec, pts, refraction=tab)
    r = rec[0]
    prof = rf.LayeredProfile(PROFILE["depth_m"], PROFILE["speed_m_s"], 60.0)
    errs = []
    for ip in range(len(pts)):
        for ch in range(0, r.samples.n_channels, 37):
            tau = reference_bp.exact_delay_profile(r, ch, pts[ip], prof)
            if tau is None or not np.isfinite(pos[ip, ch]):
                continue
            want = (float(tau) - r.samples.start_time) * r.samples.sample_rate
            errs.append(abs(pos[ip, ch] - want) / r.samples.sample_rate)
    print(f"fls_330k_3d kernel delays against the exact solve: median {np.median(errs):.2e} s, worst {max(errs):.2e} s, "
          f"{len(errs)} pairs")
    assert len(errs) > 150 and max(errs) < 2e-8, max(errs)


def test_isovelocity_profile_reproduces_todays_volume():
    """The isovelocity twin imaged with its own (constant) profile against today's volume: held under 1e-4 of the
    peak (the tables are zero; the apparent direction is rebuilt from the straight one in double)."""
    rec = _records(SCENE + "_iso", ["below_thermocline"])
    sonar = np.asarray(rec[0].rx_positions()).mean(axis=0)
    grid = _grid(_centre("below_thermocline"), sonar, 0.1, 0.5, 2.0)
    iso = {"depth": [0.0, 60.0], "speed": [1499.443, 1499.443], "water_depth": 60.0}
    a = fls3d.image_fls3d(rec, *grid).volume
    b = fls3d.image_fls3d(rec, *grid, sound_speed_profile=iso).volume
    assert np.max(np.abs(a - b)) < 1e-4 * np.max(np.abs(a)), np.max(np.abs(a - b)) / np.max(np.abs(a))


@pytest.mark.parametrize("label", ["below_thermocline", "above_thermocline"])
def test_corrected_peak_is_back_on_the_twin_in_three_dimensions(label):
    """fls_330k_3d_thermocline's targets below and above the thermocline. Ignored, the peak is off the twin's in
    elevation (so in depth) and range (docs/tasks/fls_refraction_measurement.json `fls3d`); corrected, with no assumed
    depth, it is within 1 cm of the twin's peak in range, 0.05 deg in bearing, 0.25 deg in elevation and 0.45 m in
    depth (measured: below 0.00 m, +0.10 deg, +0.18 m; above +0.002 m, -0.11 deg, -0.16 m; the vertical beam is some
    8 degrees wide, so the elevation peak is broad), while ignoring the profile puts the target below 0.31 deg (0.52 m)
    and the one above 1.7 deg (2.3 m) too shallow and 0.15 m and 0.46 m off in range (measured;
    docs/tasks/fls_refraction_measurement.json `fls3d`, on a wider window)."""
    rec_p = _records(SCENE, [label])
    rec_i = _records(SCENE + "_iso", [label])
    sonar = np.asarray(rec_i[0].rx_positions()).mean(axis=0)
    grid = _grid(_centre(label), sonar, 0.6, 0.5, 6.0, 0.2, 0.0025)
    iso = _peak(fls3d.image_fls3d(rec_i, *grid))
    ign = _peak(fls3d.image_fls3d(rec_p, *grid))
    cor = _peak(fls3d.image_fls3d(rec_p, *grid, sound_speed_profile=PROFILE))
    print(f"{label}: twin (R, b, e, z) {iso[:4]}, ignored {ign[:4]}, corrected {cor[:4]}")
    assert abs(cor[0] - iso[0]) <= 0.01 and abs(cor[1] - iso[1]) <= 0.05 and abs(cor[2] - iso[2]) <= 0.25, (cor, iso)
    assert abs(cor[3] - iso[3]) <= 0.45, (cor, iso)
    assert abs(ign[2] - iso[2]) > 0.25 and abs(ign[0] - iso[0]) > 0.05, (ign, iso)  # ignored, the profile moves it
