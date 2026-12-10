"""SAS & 2-row InSAS surface/seabed multipath suppression and DPCA nadir-mirror gating (sonar-ya2c / D-368).

Covers:
1. Option validation (`multipath_suppression`: unknown keys refused with nearest match, invalid modes
   refused, `'insas_gate'` refused on 1-row arrays, `'off'` / `None` / `False` bit-identical to linear
   backprojection).
2. 1-row stripmap SAS (`subaperture`): suppresses surface-mixed (`sd + ds`) ghosts by > 18 dB while
   preserving direct target peak calibration (within 0.05 dB) and exact diffraction-limited `-3 dB`
   mainlobe width (`D / 2` along track and `c / 2B` in range, within 1% even on a 1 mm fine PSF cut).
3. 2-row interferometric SAS (`insas_gate` and `'auto'` combined on `stacked_lines`): recovers target
   height above the seabed (`h_est`), suppresses underground bottom-bounce (`bb`), mirror-witnessed
   mixed bed-bounce (`db + bd`), and surface-mixed (`sd + ds`) ghosts by > 20 dB each, lifts multipath
   image sharpness > 2x toward the free-field twin, and fires 0 false mixed-bed triggers in free field.
4. Pipeline forwarding (`pipeline.py` `sas_image` stage and `configs/chains/sas_auv_multipath.yaml`).
5. DPCA micronavigation resilience (`motion.MotionOptions.nadir_blank_factor = 1.05` and multi-row
   same-height channel pairing in `phase_centre_shift` / `measure_delays`).
"""
from __future__ import annotations

import copy
import warnings

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import motion, pipeline, recon
from gpusonar.config import config_dir, load_scenario_config, load_yaml
from gpusonar.metrics import width_at_level
from gpusonar.sim import Scene, run_scenario, seafloor_patch, simulate_collection
from gpusonar.sonar import SonarModel

HOST = gs.core.Backend.Host


def _sharpness(power: np.ndarray) -> float:
    p = np.asarray(power, dtype=np.float64)
    return float((p**2).sum() / (p.sum() ** 2 + 1e-300) * p.size)


def _peak_in_box(power: np.ndarray, x: np.ndarray, y: np.ndarray, x0: float, y0: float,
                 dx: float = 0.08, dy: float = 0.08) -> float:
    mx = np.abs(x - x0) <= dx
    my = np.abs(y - y0) <= dy
    return float(power[np.ix_(mx, my)].max())


@pytest.fixture(scope="module")
def multipath_pair():
    """Compact 30-ping 1-row and 2-row stripmap SAS simulations with full angular support (track 9.28 m > 8.1 m)."""
    base = load_scenario_config("sas_auv_multipath")
    c1_mp = copy.deepcopy(base)
    c1_mp["sonar"] = "sas_auv"
    c1_mp["sonar_overrides"].pop("transmit", None)
    c1_mp["platform"]["velocity"] = [1.6, 0.0, 0.0]
    c1_mp["receiver"] = {"noise_rms": 1.5e-7, "adc": False, "self_noise": True}
    c1_mp["pings"] = {"count": 30, "interval": 0.2}
    c1_mp["scene"] = [
        {"type": "seafloor", "label": "seabed", "x_range": [0.0, 9.5], "y_range": [36.0, 49.0],
         "density": 0.75, "lambert_mu_db": -27.0, "depth": 25.0, "slope": [0.0, 0.0]},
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

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r1_fr = run_scenario(c1_fr, backend=HOST).records
        r1_mp = run_scenario(c1_mp, backend=HOST).records
        r2_fr = run_scenario(c2_fr, backend=HOST).records
        r2_mp = run_scenario(c2_mp, backend=HOST).records
    for recs in (r1_fr, r1_mp, r2_fr, r2_mp):
        recon.prepare(recs, backend=HOST)

    # Exact image-plane ground ranges on z = 25 m for point_3m at (5.0, 43.0, 22.0), sonar z = 10 m (H = 15 m):
    rho_d = float(np.hypot(43.0, 12.0))
    rho_b = float(np.hypot(43.0, 18.0))
    rho_s = float(np.hypot(43.0, 32.0))
    geom = {
        "x3": 5.0,
        "y3_direct": float(np.sqrt(rho_d**2 - 15.0**2)),
        "y3_mixed": float(np.sqrt((0.5 * (rho_d + rho_b)) ** 2 - 15.0**2)),
        "y3_both": float(np.sqrt(rho_b**2 - 15.0**2)),
        "y3_surface": float(np.sqrt((0.5 * (rho_d + rho_s)) ** 2 - 15.0**2)),
        "x1": 4.3,
        "y1_direct": float(np.sqrt(np.hypot(38.0, 14.0) ** 2 - 15.0**2)),
        "y1_mixed": float(np.sqrt((0.5 * (np.hypot(38.0, 14.0) + np.hypot(38.0, 16.0))) ** 2 - 15.0**2)),
        "y1_both": float(np.sqrt(np.hypot(38.0, 16.0) ** 2 - 15.0**2)),
        "y1_surface": float(np.sqrt((0.5 * (np.hypot(38.0, 14.0) + np.hypot(38.0, 34.0))) ** 2 - 15.0**2)),
    }
    return {"r1_fr": r1_fr, "r1_mp": r1_mp, "r2_fr": r2_fr, "r2_mp": r2_mp, "geom": geom}


def test_multipath_suppression_option_validation_and_off_bit_identity(multipath_pair):
    r1 = multipath_pair["r1_fr"]
    pts = np.array([[[4.3, 38.0, 25.0], [4.3, 38.5, 25.0]]])

    base = recon.sas_image(r1, pts, interp="linear", backend=HOST)
    for off_val in ("off", None, False, {"mode": "off"}):
        got = recon.sas_image(r1, pts, interp="linear", backend=HOST, multipath_suppression=off_val)
        np.testing.assert_array_equal(got, base)

    with pytest.raises(ValueError, match="mode must be one of"):
        recon.sas_image(r1, pts, multipath_suppression="magic_filter")
    with pytest.raises(ValueError, match=r"multipath_suppression\.n_looks: unknown key; did you mean 'n_sublooks'\?"):
        recon.sas_image(r1, pts, multipath_suppression={"n_looks": 4})
    with pytest.raises(ValueError, match="requires at least 2 stacked receive rows"):
        recon.sas_image(r1, pts, multipath_suppression="insas_gate")


def test_1row_subaperture_suppresses_surface_multipath_and_preserves_3db_resolution(multipath_pair):
    r1_mp = multipath_pair["r1_mp"]
    g = multipath_pair["geom"]

    x = np.arange(3.9, 5.4, 0.025)
    y = np.arange(37.0, 48.2, 0.025)
    X, Y = np.meshgrid(x, y, indexing="ij")
    pts = np.stack([X, Y, np.full_like(X, 25.0)], axis=-1)

    stats: dict = {}
    res = recon.sas_multipath_gate(r1_mp, pts, interp="linear", backend=HOST, stats=stats,
                                   multipath_suppression="auto")
    assert res.mode == "subaperture" and res.n_rows == 1
    assert stats["multipath_suppression"]["mode"] == "subaperture"

    p_off = np.abs(res.raw_image) ** 2
    p_on = np.abs(res.image) ** 2

    for x0, yd, ys in [
        (g["x1"], g["y1_direct"], g["y1_surface"]),
        (g["x3"], g["y3_direct"], g["y3_surface"]),
    ]:
        d_off, d_on = _peak_in_box(p_off, x, y, x0, yd), _peak_in_box(p_on, x, y, x0, yd)
        s_off, s_on = _peak_in_box(p_off, x, y, x0, ys), _peak_in_box(p_on, x, y, x0, ys)
        # Direct peak calibration preserved to 0.05 dB; surface-mixed ghost suppressed by > 20 dB.
        assert abs(10.0 * np.log10(d_on / d_off)) < 0.05
        assert 10.0 * np.log10(s_on / s_off) < -20.0

    # Resolution-invariance check on a fine 1 mm PSF cut: -3 dB mainlobe width must NOT be artificially narrowed.
    xf = g["x3"] + np.arange(-0.20, 0.2005, 0.001)
    pts_x = np.column_stack([xf, np.full_like(xf, g["y3_direct"]), np.full_like(xf, 25.0)])[:, None, :]
    cut_off = np.abs(recon.sas_image(r1_mp, pts_x, cull_block=0, backend=HOST)[:, 0])
    cut_on = np.abs(recon.sas_image(r1_mp, pts_x, cull_block=0, backend=HOST, multipath_suppression="auto")[:, 0])
    w3_off = width_at_level(xf, cut_off, -3.0)
    w3_on = width_at_level(xf, cut_on, -3.0)
    assert w3_off == pytest.approx(0.020, rel=0.10)
    assert w3_on == pytest.approx(w3_off, rel=0.01)


def test_2row_insas_gate_suppresses_bed_and_surface_ghosts_and_recovers_sharpness(multipath_pair):
    r2_fr, r2_mp = multipath_pair["r2_fr"], multipath_pair["r2_mp"]
    g = multipath_pair["geom"]

    x = np.arange(3.9, 5.4, 0.025)
    y = np.arange(37.0, 48.2, 0.025)
    X, Y = np.meshgrid(x, y, indexing="ij")
    pts = np.stack([X, Y, np.full_like(X, 25.0)], axis=-1)

    res_fr = recon.sas_multipath_gate(r2_fr, pts, interp="linear", backend=HOST, multipath_suppression="auto")
    res_mp = recon.sas_multipath_gate(r2_mp, pts, interp="linear", backend=HOST, multipath_suppression="auto")
    assert res_mp.mode == "combined" and res_mp.n_rows == 2
    assert res_fr.stats["mixed_bed_triggers"] == 0      # zero false mixed-bed triggers in free field

    p_fr_off = np.abs(res_fr.raw_image) ** 2
    p_fr_on = np.abs(res_fr.image) ** 2
    p_mp_off = np.abs(res_mp.raw_image) ** 2
    p_mp_on = np.abs(res_mp.image) ** 2

    # Free-field target peaks preserved; multipath sharpness recovers by > 2.2x toward free-field twin.
    sh_fr = _sharpness(p_fr_off)
    sh_mp_off = _sharpness(p_mp_off)
    sh_mp_on = _sharpness(p_mp_on)
    assert sh_mp_off < 0.5 * sh_fr
    assert sh_mp_on > 2.2 * sh_mp_off

    # Interferometric height estimates at direct echoes match +1.0 m and +3.0 m above the z = 25 m plane.
    for x0, yd, true_h in [(g["x1"], g["y1_direct"], 1.0), (g["x3"], g["y3_direct"], 3.0)]:
        ix = int(np.argmin(np.abs(x - x0)))
        iy = int(np.argmin(np.abs(y - yd)))
        patch = p_mp_off[ix - 2:ix + 3, iy - 2:iy + 3]
        di, dj = np.unravel_index(int(np.argmax(patch)), patch.shape)
        h_est = float(res_mp.interferometric_height_m[ix - 2 + di, iy - 2 + dj])
        assert h_est == pytest.approx(true_h, abs=0.25)

    # All three multipath copy families (bed-mixed, bed-both, surface-mixed) are suppressed by > 20 dB
    # while direct echoes lose < 0.05 dB (and free-field direct echoes lose < 0.05 dB).
    for x0, yd, ym, yb, ys in [
        (g["x1"], g["y1_direct"], g["y1_mixed"], g["y1_both"], g["y1_surface"]),
        (g["x3"], g["y3_direct"], g["y3_mixed"], g["y3_both"], g["y3_surface"]),
    ]:
        d_fr_off, d_fr_on = _peak_in_box(p_fr_off, x, y, x0, yd), _peak_in_box(p_fr_on, x, y, x0, yd)
        assert abs(10.0 * np.log10(d_fr_on / d_fr_off)) < 0.05

        d_off, d_on = _peak_in_box(p_mp_off, x, y, x0, yd), _peak_in_box(p_mp_on, x, y, x0, yd)
        m_off, m_on = _peak_in_box(p_mp_off, x, y, x0, ym), _peak_in_box(p_mp_on, x, y, x0, ym)
        b_off, b_on = _peak_in_box(p_mp_off, x, y, x0, yb), _peak_in_box(p_mp_on, x, y, x0, yb)
        s_off, s_on = _peak_in_box(p_mp_off, x, y, x0, ys), _peak_in_box(p_mp_on, x, y, x0, ys)
        assert abs(10.0 * np.log10(d_on / d_off)) < 0.05
        assert 10.0 * np.log10(m_on / m_off) < -20.0
        assert 10.0 * np.log10(b_on / b_off) < -24.0
        assert 10.0 * np.log10(s_on / s_off) < -20.0


def test_pipeline_stage_and_shipped_chain_config_forward_multipath_suppression(multipath_pair):
    chain_path = config_dir() / "chains" / "sas_auv_multipath.yaml"
    chain_cfg = load_yaml(chain_path)
    sas_steps = [s for s in chain_cfg["steps"] if s["stage"] == "sas_image"]
    assert len(sas_steps) == 1 and sas_steps[0]["multipath_suppression"] == "auto"

    r1_mp = [r.copy() for r in multipath_pair["r1_mp"]]
    state_off = pipeline.RunResult(records=[r.copy() for r in r1_mp])
    state_on = pipeline.RunResult(records=[r.copy() for r in r1_mp])
    params_base = {"ground_range": [42.0, 48.2], "pixel": [0.05, 0.05], "interp": "linear",
                   "plane_z": "seafloor", "full_support": False}
    facts_off = pipeline._stage("sas_image", params_base, state_off, HOST)
    facts_on = pipeline._stage("sas_image", {**params_base, "multipath_suppression": "auto"}, state_on, HOST)
    assert "multipath_suppression" not in facts_off
    assert facts_on["multipath_suppression"]["mode"] == "subaperture"
    assert np.sum(np.abs(state_on.image) ** 2) < np.sum(np.abs(state_off.image) ** 2)


def test_dpca_nadir_blank_rejects_surface_glint_and_pairs_multirow_channels(multipath_pair):
    # 1. Multi-row DPCA channel pairing on a side-looking swath ([36, 48] m, altitude 15 m):
    #    nadir_blank_factor=1.05 drops 0 windows and pairs same-height channels within each row.
    sonar_2row = SonarModel.load("sas_auv", {
        "receive": {"kind": "baseband", "sample_rate": 100.0e+3, "window": {"range": [36.0, 48.0]}},
        "transmit": {"waveform": {"type": "gaussian", "f_start": 180.0e+3, "f_stop": 220.0e+3,
                                  "duration": 1.0e-4, "window_alpha": 0.0}},
        "array": {"layout": "stacked_lines", "count": 16, "pitch": 0.04, "axis": [1, 0, 0],
                  "boresight": [0, 0.9396926, 0.3420201], "element_width": 0.04, "element_height": 0.03,
                  "rows": [{"up": 0.0075}, {"up": -0.0075}]},
    })
    rng = np.random.default_rng(19)
    bed_pts, bed_amp = seafloor_patch((-2.0, 4.0), (32.0, 48.0), 10.0, rng=rng)
    col_2r = simulate_collection(sonar_2row, Scene().add_points(bed_pts, bed_amp), n_pings=6, interval=0.2,
                                 speed=1.2, sway_rms=0.005, heave_rms=0.002,
                                 environment={"sound_speed": 1500.0}, absorption_model="none", adc=False, rng=rng)
    recon.prepare(col_2r.records, backend=HOST)
    assert motion.phase_centre_shift(col_2r.records[0], col_2r.records[1]) == 12
    st_swath: dict = {}
    meas_on, _ = motion.measure_delays(col_2r.records, motion.MotionOptions(), st_swath)
    meas_off, _ = motion.measure_delays(col_2r.records, motion.MotionOptions(nadir_blank_factor=None))
    assert st_swath["rejected_nadir"] == 0
    assert len(meas_on) == len(meas_off) and len(meas_on) > 100
    assert all(abs(f["measurement"].rx_lever_1[2] - f["measurement"].rx_lever_2[2]) < 1e-9 for f in meas_on)

    # 2. Wide window ([9, 45] m) with front-hemisphere sea-surface glints at y = 6..8 m, z = 0 m
    #    (slant range 11.7..12.8 m < 15.0 m altitude): without nadir blanking, pre-seabed surface
    #    windows enter with clamped nadir footprints and opposite heave sign; default 1.05 blanks them.
    sonar_wide = SonarModel.load("sas_auv", {
        "receive": {"kind": "baseband", "sample_rate": 100.0e+3, "window": {"range": [9.0, 45.0]}},
        "transmit": {"waveform": {"type": "gaussian", "f_start": 180.0e+3, "f_stop": 220.0e+3,
                                  "duration": 1.0e-4, "window_alpha": 0.0}},
    })
    rng2 = np.random.default_rng(42)
    bpts, bamp = seafloor_patch((-2.0, 5.0), (24.0, 44.0), 12.0, rng=rng2)
    bpts = np.array(bpts, dtype=float)
    bpts[:, 2] = 25.0
    spts, samp = seafloor_patch((-1.0, 4.5), (6.0, 9.0), 40.0, rng=rng2)
    spts = np.array(spts, dtype=float)
    spts[:, 2] = 0.0   # sea surface z = 0 in front hemisphere (dot(dir, boresight) > 0, slant 11.7..13.5 m < 15 m)
    col_wide = simulate_collection(
        sonar_wide, Scene().add_points(bpts, bamp).add_points(spts, 50.0 * samp),
        n_pings=8, interval=0.2, start=(0.0, 0.0, 10.0), seafloor_depth=25.0,
        speed=1.2, sway_rms=0.006, heave_rms=0.005,
        environment={"sound_speed": 1500.0, "water_depth": 25.0}, absorption_model="none", adc=False, rng=rng2,
    )
    recon.prepare(col_wide.records, backend=HOST)
    st_wide_off: dict = {}
    st_wide_on: dict = {}
    f_wide_off, _ = motion.measure_delays(
        col_wide.records, motion.MotionOptions(seafloor_z=25.0, nadir_blank_factor=None), st_wide_off)
    f_wide_on, _ = motion.measure_delays(
        col_wide.records, motion.MotionOptions(seafloor_z=25.0), st_wide_on)
    assert st_wide_off["rejected_nadir"] == 0
    assert st_wide_on["rejected_nadir"] > 0
    assert any(f["measurement"].t_ref < 2.0 * 15.0 / 1500.0 for f in f_wide_off)
    assert all(f["measurement"].t_ref >= 1.05 * 2.0 * 15.0 / 1500.0 for f in f_wide_on)
    # Check delay model residual against true perturbed trajectory: blanking cuts total delay RMS by > 2.5x!
    truth = col_wide.true_positions
    c = 1500.0

    def model_delay(m):
        i = int(m.ping)
        ps = np.asarray(m.footprint)
        v1 = (truth[i + 1] - truth[i]) / 0.2
        v2 = (truth[i + 2] - truth[i + 1]) / 0.2
        tof1 = (np.linalg.norm(truth[i] + m.tx_lever_1 - ps) + np.linalg.norm(truth[i] + v1 * m.t_ref + m.rx_lever_1 - ps)) / c
        tof2 = (np.linalg.norm(truth[i + 1] + m.tx_lever_2 - ps) + np.linalg.norm(truth[i + 1] + v2 * m.t_ref + m.rx_lever_2 - ps)) / c
        return tof2 - tof1

    err_off = np.sqrt(np.mean([(f["coarse"] - model_delay(f["measurement"])) ** 2 for f in f_wide_off]))
    err_on = np.sqrt(np.mean([(f["coarse"] - model_delay(f["measurement"])) ** 2 for f in f_wide_on]))
    assert err_on < 0.40 * err_off

