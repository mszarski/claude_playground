"""sonar-xp9i phase 2: the backprojection kernel's sound-speed profile correction (opt-in).

The kernel (libs/recon backproject_kernel.hpp, BpProfileTable) takes each leg's travel time through a depth-only
profile from tables built by recon/profile.py (libs/sim refraction.cpp's earliest-path solve on a grid). Oracles:
the exact solve per point and per element (tests/python/reference_bp.py with `profile`, which calls the refracted
tier's NumPy solver and shares no code with the tables or the kernel); the isovelocity limit (today's image); and the
phase 1 scenes, where the corrected image must put the targets back. Tolerances are set from the measured values
stated beside each (docs/PHYSICS_NOTES.md Sec. 47.9)."""

import copy
import warnings

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import recon
from gpusonar.config import load_scenario_config
from gpusonar.recon.profile import profile_table
from gpusonar.sim import refraction as rf
from gpusonar.sim.simulator import run_scenario

import reference_bp

H = gs.core.Backend.Host
FLS_PROFILE = {"depth": [0.0, 18.0, 25.0, 60.0], "speed": [1512.0, 1512.3, 1497.3, 1497.0], "water_depth": 60.0}
SAS_PROFILE = {"depth": [0.0, 12.0, 18.0, 25.0], "speed": [1505.0, 1505.12, 1495.12, 1495.0], "water_depth": 25.0}
C_FLS, C_SAS = 1499.443, 1505.1                     # the speeds at the sonars (what the records carry)


def _exact(profile, zs, z, r):
    prof = rf.LayeredProfile(profile["depth"], profile["speed"], profile["water_depth"])
    sol = rf.solve(prof, zs, z, r, 0, 2)
    t = np.full(len(z), np.inf)
    np.minimum.at(t, sol["point"], sol["t"])
    return t


def _bilinear(tab, r, z):
    e = tab["excess"][0].astype(float)
    ur, uz = (r - tab["r0"]) / tab["dr"], (z - tab["z0"]) / tab["dz"]
    ir, iz = np.floor(ur).astype(int), np.floor(uz).astype(int)
    fr, fz = ur - ir, uz - iz
    return (e[iz, ir] * (1 - fr) * (1 - fz) + e[iz, ir + 1] * fr * (1 - fz) + e[iz + 1, ir] * (1 - fr) * fz
            + e[iz + 1, ir + 1] * fr * fz)


@pytest.mark.parametrize("which", ["fls", "sas"])
def test_tables_against_the_exact_solve(which):
    """The default tables (recon/profile.py DEFAULT_DR, DEFAULT_DZ, DEFAULT_JUMP_TOL) interpolated as the kernel does,
    against the exact earliest path at random points of the scenes' windows. Measured (3000 points; PHYSICS_NOTES
    47.9): FLS (sonar at 24 m, 5-300 m, 0-60 m deep) median 3.7e-11 s, 99th percentile 3.8e-9 s, worst 5.0e-9 s
    (0.21 degree of phase at 120 kHz one way), 24 points (0.8 %) in cells dropped around a jump of the earliest
    boundary-free path; SAS (10 m, 5-60 m, 0-25 m) 2.3e-11, 1.7e-9, 4.1e-9 s, 22 points dropped. Held: 99th percentile
    under 6e-9 s, worst under 1e-8 s (D-06's budget, 1 degree at 120 kHz, is 2.3e-8 s), at most 2 % dropped, at most
    5 points with a tabulated path the solve does not have (measured 1, at a shadow edge)."""
    profile, zs, c, rmax, span = ((FLS_PROFILE, 24.0, C_FLS, 300.0, (0.0, 60.0)) if which == "fls"
                                  else (SAS_PROFILE, 10.0, C_SAS, 60.0, (0.0, 25.0)))
    tab = profile_table(profile, [zs], c, rmax, span)
    rng = np.random.default_rng(1)
    r, z = rng.uniform(5.0, rmax - 1.0, 3000), rng.uniform(*span, 3000)
    t = _exact(profile, zs, z, r)
    got = np.hypot(r, z - zs) / c + _bilinear(tab, r, z)
    ok = np.isfinite(t) & np.isfinite(got)
    err = np.abs(got[ok] - t[ok])
    assert np.percentile(err, 99) < 6e-9 and err.max() < 1e-8, (np.percentile(err, 99), err.max())
    assert np.sum(np.isfinite(t) & ~np.isfinite(got)) <= 0.02 * len(t)
    assert np.sum(~np.isfinite(t) & np.isfinite(got)) <= 5


def test_isovelocity_tables_are_zero():
    tab = profile_table({"depth": [0.0, 60.0], "speed": [1500.0, 1500.0], "water_depth": 60.0}, [24.0], 1500.0, 100.0,
                        (0.0, 60.0))
    # the row at the sensor's own depth is solved 1 um off it on the direct family (PHYSICS_NOTES 47.3): 6.7e-10 s at
    # the shortest ranges there (measured 9.4e-10 s), and the node at range 0 on it points down (dsin 0.71); everywhere
    # else rounding (measured 6.5e-13 s and a sine 2.0e-10, next to that row)
    assert np.nanmax(np.abs(tab["excess"])) < 1e-9
    rest = [np.delete(tab[k][0], [24 * 20], axis=0) for k in ("excess", "dsin")]
    assert np.nanmax(np.abs(rest[0])) < 1e-12 and np.nanmax(np.abs(rest[1])) < 1e-9
    assert np.all(np.isfinite(tab["excess"]))


def _points_records(name, positions, pings=1, fidelity=None):
    cfg = copy.deepcopy(load_scenario_config(name, None, expand=False))
    cfg["scene"] = [{"type": "points", "label": f"p{i}", "positions": [list(p)], "target_strength_db": 0.0}
                    for i, p in enumerate(positions)]
    cfg["reverberation"] = []
    cfg["receiver"] = {"adc": False}
    cfg["pings"] = dict(cfg["pings"], count=pings)
    if fidelity:
        cfg["fidelity"] = fidelity
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_scenario(cfg).records


def test_kernel_delays_against_the_exact_solve():
    """core.debug_delays (the kernel's reference delay, element differential and split, exactly as it runs) with the
    FLS profile against reference_bp.exact_delay_profile (the exact solve for each element). Measured over every
    fourth of 128 elements and the 37 of 40 points with a boundary-free path (1184 pairs; the transmitter 0.1 m below
    the array, each with its own table): median 4.6e-10 s, worst 9.1e-9 s (0.39 degree of phase at 120 kHz; the
    tables' interpolation and the element differential on the apparent geometry, PHYSICS_NOTES 47.9). Held under
    2e-8 s (D-06's 1 degree is 2.3e-8 s)."""
    rec = _points_records("fls_120k_thermocline", [[150.0, 0.0, 30.0]])
    recon.prepare(rec, backend=H)
    rng = np.random.default_rng(2)
    pts = np.column_stack([rng.uniform(40.0, 280.0, 40), rng.uniform(-60.0, 60.0, 40), rng.uniform(26.0, 59.0, 40)])
    tab = recon.profile.table_for(rec, pts, FLS_PROFILE)
    pos, _ = gs.core.debug_delays(rec, pts, refraction=tab)
    r = rec[0]
    prof = rf.LayeredProfile(FLS_PROFILE["depth"], FLS_PROFILE["speed"], 60.0)
    worst, n = 0.0, 0
    errs = []
    for ip in range(len(pts)):
        for ch in range(0, r.samples.n_channels, 4):
            tau = reference_bp.exact_delay_profile(r, ch, pts[ip], prof)
            if tau is None:                                       # no boundary-free path (a shadow zone)
                continue
            want = (float(tau) - r.samples.start_time) * r.samples.sample_rate
            if not np.isfinite(pos[ip, ch]):
                continue
            errs.append((abs(pos[ip, ch] - want) / r.samples.sample_rate, ip, ch))
    errs.sort()
    print("delay errors: median %.2e worst %s count %d" % (errs[len(errs) // 2][0], errs[-3:], len(errs)))
    worst = errs[-1][0]
    assert len(errs) > 300
    assert worst < 2e-8, worst


def test_metal_arithmetic_delays_against_the_double_kernel():
    """sonar-cto5: the Metal kernel's profile path in its double-single arithmetic (ds_float.hpp, the functions
    backproject_metal.metal calls, run on the host: core.debug_delays(arithmetic="metal")) against the double kernel
    (arithmetic="double") on the FLS thermocline's real tables, every element of 128 at 60 points, moving platform.
    Bound (docs/METAL.md, "The sound-speed profile correction"): the same pixels dropped; sample position within
    2e-5 samples (5e-10 s at 40 kHz) and carrier phase within 2e-5 cycles; measured worst stated in the print. The
    Metal path's error against the exact solve is then the double kernel's (test_kernel_delays_against_the_exact_solve,
    9.1e-9 s) plus at most 5e-10 s, here checked directly on a subset."""
    rec = _points_records("fls_120k_thermocline", [[150.0, 0.0, 30.0]])
    recon.prepare(rec, backend=H)
    rng = np.random.default_rng(5)
    pts = np.column_stack([rng.uniform(40.0, 280.0, 60), rng.uniform(-60.0, 60.0, 60), rng.uniform(1.0, 59.0, 60)])
    tab = recon.profile.table_for(rec, pts, FLS_PROFILE)
    pd, cd = gs.core.debug_delays(rec, pts, refraction=tab)
    pm, cm = gs.core.debug_delays(rec, pts, refraction=tab, arithmetic="metal")
    assert np.array_equal(np.isfinite(pd), np.isfinite(pm))
    ok = np.isfinite(pd)
    assert ok.sum() > 0.5 * ok.size
    dpos = np.abs(pm[ok] - pd[ok])
    dcyc = np.abs((cm[ok] - cd[ok] + 0.5) % 1.0 - 0.5)
    print(f"Metal arithmetic against double: sample position worst {dpos.max():.2e} (median {np.median(dpos):.2e}), "
          f"phase worst {dcyc.max():.2e} cycles, {ok.sum()} element delays, {(~ok).sum()} dropped by both")
    assert dpos.max() < 2e-5 and dcyc.max() < 2e-5, (dpos.max(), dcyc.max())
    # without a profile the emulation is the existing Metal path: the same bound against the double kernel
    pd0, cd0 = gs.core.debug_delays(rec, pts)
    pm0, cm0 = gs.core.debug_delays(rec, pts, arithmetic="metal")
    assert np.max(np.abs(pm0 - pd0)) < 2e-5 and np.max(np.abs((cm0 - cd0 + 0.5) % 1.0 - 0.5)) < 2e-5
    # the exact solve on a subset: Metal arithmetic within D-06's budget as the double kernel is
    r = rec[0]
    prof = rf.LayeredProfile(FLS_PROFILE["depth"], FLS_PROFILE["speed"], 60.0)
    worst = 0.0
    for ip in range(0, len(pts), 3):
        for ch in range(0, r.samples.n_channels, 16):
            tau = reference_bp.exact_delay_profile(r, ch, pts[ip], prof)
            if tau is None or not np.isfinite(pm[ip, ch]):
                continue
            want = (float(tau) - r.samples.start_time) * r.samples.sample_rate
            worst = max(worst, abs(pm[ip, ch] - want) / r.samples.sample_rate)
    print(f"Metal arithmetic against the exact solve: worst {worst:.2e} s")
    assert 0.0 < worst < 2e-8, worst


@pytest.mark.skipif(not (gs.core.metal_compiled() and gs.core.metal_available()), reason="no Metal device (never run: "
                    "docs/METAL.md says what to run first on a Mac)")
def test_profile_correction_metal_equals_host():
    """sonar-cto5, on Apple hardware only (skips here; it has never run): the FLS fan with the profile correction on the
    Metal backend against the host, within 1e-4 of the peak, as tests/python/test_refraction_device.py holds CUDA."""
    rec = _points_records("fls_120k_thermocline", [[200.0, -20.0, 45.0]])
    ranges, bearings = np.arange(190.0, 215.0, 0.05), np.radians(np.arange(-10.0, 0.0, 0.1))
    kw = dict(interp="sinc", window="hann", sound_speed_profile=FLS_PROFILE, image_depth=45.0)
    a = recon.fan_image(rec, ranges, bearings, backend=H, **kw).image
    b = recon.fan_image(rec, ranges, bearings, backend=gs.core.Backend.Metal, **kw).image
    assert np.max(np.abs(a - b)) < 1e-4 * np.max(np.abs(a)), np.max(np.abs(a - b)) / np.max(np.abs(a))


def test_metal_arithmetic_refuses_an_unknown_name():
    rec = _points_records("fls_120k_thermocline_iso", [[150.0, 0.0, 30.0]])
    with pytest.raises(ValueError, match="arithmetic"):
        gs.core.debug_delays(rec, np.array([[150.0, 0.0, 30.0]]), arithmetic="half")


def test_image_against_the_reference_backprojector():
    """A few pixels around a target below the thermocline: the kernel with the profile against reference_bp with the
    exact solve per element (linear interpolation in both). Measured relative difference 2e-4 of the peak; held under
    5e-3."""
    target = [200.0, -20.0, 45.0]
    rec = _points_records("fls_120k_thermocline", [target])
    recon.prepare(rec, backend=H)
    pts = np.array(target) + np.array([[dx, 0.0, 0.0] for dx in np.linspace(-0.06, 0.06, 7)])
    tab = recon.profile.table_for(rec, pts, FLS_PROFILE)
    got = gs.core.backproject(rec, pts, interp="linear", refraction=tab)
    want = reference_bp.backproject(rec, pts, interp="linear", profile=FLS_PROFILE)
    peak = np.max(np.abs(want))
    assert np.max(np.abs(got - want)) < 5e-3 * peak, np.max(np.abs(got - want)) / peak


def test_isovelocity_profile_reproduces_todays_image():
    """The isovelocity twin imaged with its own (constant) profile against today's kernel: measured worst difference
    3e-6 of the peak (the tables are zero; the apparent direction is rebuilt from the straight one in double and the
    speed at the array is the record's); held under 1e-4."""
    rec = _points_records("fls_120k_thermocline_iso", [[200.0, -20.0, 45.0], [150.0, 20.0, 8.0]])
    iso = {"depth": [0.0, 60.0], "speed": [C_FLS, C_FLS], "water_depth": 60.0}
    ranges, bearings = np.arange(145.0, 210.0, 0.05), np.radians(np.arange(-10.0, 10.0, 0.1))
    a = recon.fan_image(rec, ranges, bearings, backend=H).image
    b = recon.fan_image(rec, ranges, bearings, backend=H, sound_speed_profile=iso).image
    assert np.max(np.abs(a - b)) < 1e-4 * np.max(np.abs(a)), np.max(np.abs(a - b)) / np.max(np.abs(a))


def test_without_the_option_nothing_changes():
    """No profile: `refraction=None` and an absent argument are the same call (the kernel's profile path is never
    entered: bit for bit; the image of every option against the pre-change module was compared bit for bit when the
    option was added, docs/tasks/FLS_REFRACTION.md)."""
    rec = _points_records("fls_120k_thermocline_iso", [[150.0, 0.0, 30.0]])
    recon.prepare(rec, backend=H)
    pts = np.column_stack([np.linspace(140, 160, 50), np.zeros(50), np.full(50, 24.0)])
    assert np.array_equal(gs.core.backproject(rec, pts), gs.core.backproject(rec, pts, refraction=None))


def test_refusals():
    rec = _points_records("fls_120k_thermocline_iso", [[150.0, 0.0, 30.0]])
    recon.prepare(rec, backend=H)
    pts = np.array([[150.0, 0.0, 30.0]])
    tab = recon.profile.table_for(rec, pts, FLS_PROFILE)
    if not gs.core.metal_compiled():
        # sonar-cto5: the option is no longer refused on Metal (D-332 refused it there, with "Metal" in the message;
        # this check replaced that one); a build without Metal still refuses the backend itself
        with pytest.raises(RuntimeError, match="not compiled"):
            gs.core.backproject(rec, pts, refraction=tab, backend=gs.core.Backend.Metal)
    with pytest.raises(ValueError, match="missing key"):
        gs.core.backproject(rec, pts, refraction={"excess": tab["excess"]})
    bad = dict(tab, c_ref=-1.0)
    with pytest.raises(ValueError, match="incomplete"):
        gs.core.backproject(rec, pts, refraction=bad)


# --- the phase 1 scenes: the correction puts the targets back -------------------------------------------------------

def _peak(power, ranges, bearings):
    from scipy import ndimage
    i, j = np.unravel_index(np.argmax(power), power.shape)
    lab, _ = ndimage.label(power >= 0.5 * power[i, j])
    return ranges[i], bearings[j], power[i, j], int(np.sum(lab == lab[i, j]))


@pytest.mark.parametrize("target", [[200.0, -20.0, 45.0], [150.0, 20.0, 8.0]])
def test_fls_corrected_peak_is_back_on_the_twin(target):
    """`fls_120k_thermocline`'s targets below and above the thermocline as 0 dB points, one ping. Today's image puts
    them 0.30 m and 0.12 m long of the isovelocity twin's peak (phase 1); the corrected image, on the target's depth,
    puts the peak within one range cell (2 cm grid; fls_120k resolves 3.75 cm) and one bearing step (0.05 degree) of the
    twin's. Measured (docs/tasks/fls_refraction_measurement.json, `fls` `corrected`): 0.02 m and 0.00 m, 0.00 degree.
    The -3 dB area of the target below is the twin's (measured ratio 1.00, held 0.9-1.1). The target above: see
    test_fls_above_the_thermocline_is_focused_on_a_fine_grid (its 1.85 on this grid is the grid's, sonar-zbnm)."""
    rec_p = _points_records("fls_120k_thermocline", [target])
    rec_i = _points_records("fls_120k_thermocline_iso", [target])
    sonar = np.asarray(rec_i[0].rx_positions()).mean(axis=0)
    d = np.asarray(target) - sonar
    r0 = float(np.linalg.norm(d))
    b0 = float(np.degrees(np.arcsin(d[1] / r0)))
    ranges, bearings = np.arange(r0 - 1.0, r0 + 1.0, 0.02), np.arange(b0 - 1.5, b0 + 1.5, 0.05)
    kw = dict(interp="sinc", window="hann", backend=H)
    iso = np.abs(recon.fan_image(rec_i, ranges, np.radians(bearings), **kw).image) ** 2
    cor = np.abs(recon.fan_image(rec_p, ranges, np.radians(bearings), sound_speed_profile=FLS_PROFILE,
                                 image_depth=target[2], **kw).image) ** 2
    ri, bi, _, ai = _peak(iso, ranges, bearings)
    rc, bc, _, ac = _peak(cor, ranges, bearings)
    assert abs(rc - ri) <= 0.0201 and abs(bc - bi) <= 0.0501, (rc - ri, bc - bi)
    if target[2] > 24.0:
        assert 0.9 < ac / ai < 1.1, ac / ai


def test_fls_above_the_thermocline_is_focused_on_a_fine_grid():
    """sonar-zbnm (SIM-3): the target above the thermocline ([150, 20, 8], the sonar at 24 m below it) was reported
    defocused, its corrected -3 dB area 1.85 times the twin's (D-332's measurement and FLS_REFRACTION.md). That ratio
    is the 2 cm x 0.05 degree grid's: fls_120k resolves 3.75 cm, so the -3 dB region is one or two range pixels deep
    depending on where the peak falls between samples (the twin's second-highest range sample -3.2 dB, the corrected
    image's -0.8 dB). On a 2 mm x 0.01 degree grid (measured 2026-12-08): area ratio 1.016, peak on the twin's within
    6 mm and 0.00 degree. Held: area within 0.9-1.1 of the twin's (the playbook asked <= 1.10).

    Its level, 6.4 dB under the twin's on that grid, is the record's, not the image's: the kernel's peak equals the
    exact backprojection's (reference_bp with the profile solved for each element, no tables, no element
    differential) within 0.5 dB (measured -0.00004 dB), and the kernel's delays to points about it are within 5.0e-9 s of
    the exact solve per element (0.22 degree at 120 kHz; measured, median 1.4e-9 s). The record is weaker: each leg
    of the direct path is 1.7 dB under spherical spreading through the thermocline (the refracted tier's amplitude) and
    leaves the array 11.5 degrees up where the straight line is 6.1 (the vertical beam). Per-element horizontal range
    lookup in BpProfileTable (the playbook's proposed cure) is therefore not built: there is no focus to recover."""
    target = [150.0, 20.0, 8.0]
    rec_p = _points_records("fls_120k_thermocline", [target])
    rec_i = _points_records("fls_120k_thermocline_iso", [target])
    sonar = np.asarray(rec_i[0].rx_positions()).mean(axis=0)
    d = np.asarray(target) - sonar
    r0 = float(np.linalg.norm(d))
    b0 = float(np.degrees(np.arcsin(d[1] / r0)))
    ranges, bearings = np.arange(r0 - 0.15, r0 + 0.15, 0.002), np.arange(b0 - 1.2, b0 + 1.2, 0.01)
    kw = dict(interp="sinc", window="hann", backend=H)
    iso = np.abs(recon.fan_image(rec_i, ranges, np.radians(bearings), **kw).image) ** 2
    cor = np.abs(recon.fan_image(rec_p, ranges, np.radians(bearings), sound_speed_profile=FLS_PROFILE,
                                 image_depth=target[2], **kw).image) ** 2
    ri, bi, wi, ai = _peak(iso, ranges, bearings)
    rc, bc, wc, ac = _peak(cor, ranges, bearings)
    assert abs(rc - ri) <= 0.01 and abs(bc - bi) <= 0.0101, (rc - ri, bc - bi)
    assert 0.9 < ac / ai < 1.1, ac / ai
    # the image's value against the exact backprojection's at the corrected peak
    recon.prepare(rec_p, backend=H)
    u = np.array([np.cos(np.radians(bc)), np.sin(np.radians(bc))])
    pts = []
    for dr in (0.0,):                                # the exact solve is slow: the peak pixel only
        rg = rc + dr
        horiz = np.sqrt(max(rg * rg - (target[2] - sonar[2]) ** 2, 0.0))
        pts.append([sonar[0] + horiz * u[0], sonar[1] + horiz * u[1], target[2]])
    pts = np.asarray(pts)
    tab = recon.profile.table_for(rec_p, pts, FLS_PROFILE)
    got = np.abs(gs.core.backproject(rec_p, pts, interp="linear", refraction=tab))
    want = np.abs(reference_bp.backproject(rec_p, pts, interp="linear", profile=FLS_PROFILE))
    assert abs(20.0 * np.log10(got.max() / want.max())) < 0.5, (got.max(), want.max())
    assert 10.0 * np.log10(wc / wi) < -5.0          # the record's level, stated above (measured -6.44 dB)


@pytest.mark.parametrize("label", ["point_3m", "point_1m"])
def test_sas_corrected_focus_is_the_twins(label):
    """`sas_auv_thermocline`'s point targets, 40 of its 90 pings, imaged on the target's depth (2 mm grid). Today's image
    shifts them 0.18 m out in ground range and loses 1.7 to 3.1 dB of focus with a -3 dB area 1.23 to 1.27 times the
    twin's (phase 1, 90 pings). Corrected: the peak within one pixel of the twin's and the -3 dB area within 10 % of
    it (measured with 90 pings: shift 0.000 m, area ratio 1.00 for both), and the peak's value equal to the exact
    solve's (reference_bp with the profile, every element and ping; both without the beam limit) within 0.1 dB: the focus is the best the record
    allows. The level against the twin (measured -1.23 dB at 3 m above the bed, +0.08 dB at 1 m, 90 pings) is the
    records' own: kernel delays match the exact solve to 5 ns here (0.35 degree at 200 kHz), so what the correction
    leaves is in the echo (the curved paths' spreading and the beams at the curved angles), which no imaging undoes."""
    cfg = copy.deepcopy(load_scenario_config("sas_auv_thermocline", None, expand=False))
    pts = {i["label"]: i["positions"][0] for i in cfg["scene"] if i["type"] == "points"}
    p = pts[label]
    images, recs = {}, {}
    for which in ("sas_auv_thermocline", "sas_auv_thermocline_iso"):
        c = copy.deepcopy(load_scenario_config(which, None, expand=False))
        c["scene"] = [i for i in c["scene"] if i.get("label") == label]
        c["pings"] = dict(c["pings"], count=40)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            recs[which] = run_scenario(c).records
        recon.prepare(recs[which], backend=H)
    x, y = np.arange(p[0] - 0.05, p[0] + 0.05, 0.002), np.arange(p[1] - 0.05, p[1] + 0.05, 0.002)
    X, Y = np.meshgrid(x, y, indexing="ij")
    plane = np.stack([X, Y, np.full_like(X, float(p[2]))], axis=-1)
    iso = np.abs(recon.sas_image(recs["sas_auv_thermocline_iso"], plane, interp="linear", backend=H)) ** 2
    cor = np.abs(recon.sas_image(recs["sas_auv_thermocline"], plane, interp="linear", backend=H,
                                 sound_speed_profile=SAS_PROFILE)) ** 2
    from scipy import ndimage
    out = {}
    for key, im in (("iso", iso), ("cor", cor)):
        i = int(np.argmax(im))
        lab, _ = ndimage.label(im >= 0.5 * im.flat[i])
        out[key] = (X.flat[i], Y.flat[i], im.flat[i], int(np.sum(lab == lab.flat[i])))
    assert abs(out["cor"][0] - out["iso"][0]) <= 0.0021 and abs(out["cor"][1] - out["iso"][1]) <= 0.0021, out
    assert 0.9 < out["cor"][3] / out["iso"][3] < 1.1, out
    # the peak pixel without the beam limit (reference_bp has none), the kernel against the exact solve
    k = int(np.argmax(cor))
    pix = plane.reshape(-1, 3)[k:k + 1]
    kern = gs.core.backproject(recs["sas_auv_thermocline"], pix, interp="linear",
                               refraction=recon.profile.table_for(recs["sas_auv_thermocline"], pix, SAS_PROFILE))
    exact = reference_bp.backproject(recs["sas_auv_thermocline"], pix, interp="linear", profile=SAS_PROFILE)
    assert abs(20.0 * np.log10(abs(kern[0]) / abs(exact[0]))) < 0.1, (abs(kern[0]), abs(exact[0]))


def test_a_receiver_moving_vertically_is_imaged_through_the_profile():
    """sonar-87rm: table_for listed the two ends of a vertically moving receiver's travel during the flight as exact
    sensor depths, which the kernel (within 1e-4 m of one, else no contribution) missed between them. Measured before:
    a fan image of the FLS thermocline test scene with 0.5 m/s of vertical speed was 99.5 % empty (NaN or zero), peak
    0.00018 against 0.0228 still. Now nodes dzs apart for such a receiver: the image is there and its peak within
    1 dB of the still platform's."""
    import pathlib
    from gpusonar.recon import fls
    scene = pathlib.Path(__file__).resolve().parent / "data" / "scenes" / "fls_120k_live_thermocline.yaml"
    peaks, empty = {}, {}
    for vz in (0.0, 0.5):
        r = run_scenario(str(scene), overrides={"platform": {"velocity": [2.0, 0.0, vz]}, "pings": {"count": 1}}).records[0]
        img = np.abs(fls.fan_image([r], np.arange(140.0, 160.0, 0.05), np.radians(np.arange(5.0, 25.0, 0.5)), interp="linear",
                                   sound_speed_profile=FLS_PROFILE).image)
        peaks[vz], empty[vz] = float(np.nanmax(img)), float(np.mean(~np.isfinite(img) | (img == 0)))
    assert empty[0.5] < 0.01 and empty[0.0] < 0.01, empty
    assert abs(20 * np.log10(peaks[0.5] / peaks[0.0])) < 1.0, peaks
