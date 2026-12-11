"""Tests for opt-in `receive.element_errors` (gain, phase, and position perturbations)
and single/multi-ping least-squares element gain/phase calibration."""

from __future__ import annotations

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import calibrate, recon
from gpusonar.sim import Scene, make_pose, run_scenario, simulate_ping
from gpusonar.sonar import SonarModel

core = gs.core
C = 1500.0


def _fls_narrowband(overrides: dict | None = None) -> SonarModel:
    base = {
        "transmit": {
            "waveform": {
                "f_start": 119.5e+3,
                "f_stop": 120.5e+3,
                "duration": 10.0e-3,
            }
        },
        "receive": {
            "window": {"range": [80.0, 120.0]},
        },
    }
    if overrides:
        for k, v in overrides.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                base[k] = {**base[k], **v}
            else:
                base[k] = v
    return SonarModel.load("fls_120k", base)


@pytest.mark.parametrize("sonar_name,range_win,target_pos", [
    ("fls_120k", [30.0, 70.0], [50.0, 0.0, 0.0]),
    ("sas_minsas120", [20.0, 60.0], [0.0, 40.0, 0.0]),
    ("flank_32", [80.0, 160.0], [0.0, 120.0, 0.0]),
])
def test_off_and_disabled_are_bit_identical_across_families(sonar_name, range_win, target_pos):
    scene = Scene().add_points([target_pos], target_strength_db=0.0)
    plain = SonarModel.load(sonar_name, {"receive": {"window": {"range": range_win}}})
    disabled = SonarModel.load(sonar_name, {
        "receive": {
            "window": {"range": range_win},
            "element_errors": {
                "enabled": False,
                "gain_db_rms": 1.5,
                "phase_deg_rms": 15.0,
                "position_m_rms": 0.002,
                "seed": 7,
            },
        }
    })
    zeroed = SonarModel.load(sonar_name, {
        "receive": {
            "window": {"range": range_win},
            "element_errors": {
                "gain_db_rms": 0.0,
                "phase_deg_rms": 0.0,
                "position_m_rms": 0.0,
                "seed": 7,
            },
        }
    })

    r_plain = simulate_ping(plain, make_pose(), scene, environment={"sound_speed": C},
                            absorption_model="none", adc=False, rng=np.random.default_rng(11))
    r_dis = simulate_ping(disabled, make_pose(), scene, environment={"sound_speed": C},
                          absorption_model="none", adc=False, rng=np.random.default_rng(11))
    r_zero = simulate_ping(zeroed, make_pose(), scene, environment={"sound_speed": C},
                           absorption_model="none", adc=False, rng=np.random.default_rng(11))

    assert np.array_equal(r_plain.samples.array, r_dis.samples.array)
    assert np.array_equal(r_plain.samples.array, r_zero.samples.array)
    assert np.array_equal(r_plain.rx_positions(), r_dis.rx_positions())
    assert np.array_equal(r_plain.rx_positions(), r_zero.rx_positions())


def test_element_errors_config_validation():
    with pytest.raises(ValueError, match="unknown keys"):
        SonarModel.load("fls_120k", {"receive": {"element_errors": {"bogus": 1.0}}})
    with pytest.raises(ValueError, match="must not be negative|>= 0"):
        SonarModel.load("fls_120k", {"receive": {"element_errors": {"gain_db_rms": -0.5}}})
    with pytest.raises(ValueError, match="must not be negative|>= 0"):
        SonarModel.load("fls_120k", {"receive": {"element_errors": {"phase_deg_rms": -1.0}}})
    with pytest.raises(ValueError, match="must not be negative|>= 0|positive"):
        SonarModel.load("fls_120k", {"receive": {"element_errors": {"position_m_rms": -0.001}}})


def test_seed_determinism_independent_rng_and_fixed_per_run():
    scene = Scene().add_points([[100.0, 0.0, 0.0]], target_strength_db=0.0)
    err_cfg = {"gain_db_rms": 1.0, "phase_deg_rms": 12.0, "position_m_rms": 0.001, "seed": 42}
    s_a = _fls_narrowband({"receive": {"element_errors": err_cfg}})
    s_b = _fls_narrowband({"receive": {"element_errors": {**err_cfg, "seed": 43}}})
    s_off = _fls_narrowband()

    rng_off = np.random.default_rng(999)
    rng_on = np.random.default_rng(999)
    r_off = simulate_ping(s_off, make_pose(), scene, environment={"sound_speed": C},
                          absorption_model="none", adc=False, noise_rms=1e-4, rng=rng_off)
    r_a1 = simulate_ping(s_a, make_pose(), scene, environment={"sound_speed": C},
                         absorption_model="none", adc=False, noise_rms=1e-4, rng=rng_on)
    # Other random draws (the caller's rng) are completely untouched by element_errors.
    assert rng_off.bit_generator.state == rng_on.bit_generator.state
    assert not np.array_equal(r_off.samples.array, r_a1.samples.array)

    # Same seed -> bit-identical samples, even with noise off or fresh rng.
    r_a2 = simulate_ping(s_a, make_pose(), scene, environment={"sound_speed": C},
                         absorption_model="none", adc=False, rng=np.random.default_rng(1))
    r_a3 = simulate_ping(s_a, make_pose(), scene, environment={"sound_speed": C},
                         absorption_model="none", adc=False, rng=np.random.default_rng(2))
    assert np.array_equal(r_a2.samples.array, r_a3.samples.array)

    # Different seed -> different samples.
    r_b = simulate_ping(s_b, make_pose(), scene, environment={"sound_speed": C},
                        absorption_model="none", adc=False, rng=np.random.default_rng(1))
    assert not np.array_equal(r_a2.samples.array, r_b.samples.array)

    # Multi-ping run_scenario: fixed per element across all pings of the run.
    cfg = {
        "sonar": "fls_120k",
        "sonar_overrides": {
            "transmit": {"waveform": {"f_start": 119.5e+3, "f_stop": 120.5e+3, "duration": 10.0e-3}},
            "receive": {
                "window": {"range": [80.0, 120.0]},
                "element_errors": {"gain_db_rms": 1.0, "phase_deg_rms": 12.0, "seed": 42},
            },
        },
        "environment": {"sound_speed": C},
        "absorption": "none",
        "pings": {"count": 2, "interval": 1.0},
        "receiver": {"adc": False},
        "scene": [{"type": "points", "positions": [[100.0, 0.0, 0.0]], "target_strength_db": 0.0}],
    }
    res = run_scenario(cfg)
    assert len(res.records) == 2
    est0 = calibrate.estimate_element_gain_phase(res.records[0], [100.0, 0.0, 0.0])
    est1 = calibrate.estimate_element_gain_phase(res.records[1], [100.0, 0.0, 0.0])
    assert np.allclose(est0.gain, est1.gain, atol=1e-6)
    assert np.allclose(est0.phase, est1.phase, atol=1e-6)


def test_position_error_perturbs_synthesis_while_record_keeps_nominal_positions():
    for sonar_name, range_win, target_pos in [
        ("fls_120k", [30.0, 70.0], [50.0, 0.0, 0.0]),
        ("sas_minsas120", [20.0, 60.0], [0.0, 40.0, 0.0]),
        ("flank_32", [80.0, 160.0], [0.0, 120.0, 0.0]),
    ]:
        scene = Scene().add_points([target_pos], target_strength_db=0.0)
        nom = SonarModel.load(sonar_name, {"receive": {"window": {"range": range_win}}})
        pos_only = SonarModel.load(sonar_name, {
            "receive": {
                "window": {"range": range_win},
                "element_errors": {"position_m_rms": 0.002, "seed": 5},
            }
        })
        r_nom = simulate_ping(nom, make_pose(), scene, environment={"sound_speed": C},
                              absorption_model="none", adc=False)
        r_pos = simulate_ping(pos_only, make_pose(), scene, environment={"sound_speed": C},
                              absorption_model="none", adc=False)

        assert np.allclose(r_pos.calibration.position_offset, 0.0, atol=0.0)
        assert np.array_equal(r_pos.rx_positions(), r_nom.rx_positions())
        assert not np.allclose(r_pos.samples.array, r_nom.samples.array)

    # SAS seafloor auto-convolution falls back cleanly to points when position_m_rms > 0.
    sas_cfg = {
        "sonar": "sas_minsas120",
        "sonar_overrides": {
            "array": {"count": 16},
            "receive": {
                "window": {"range": [15.0, 35.0]},
                "element_errors": {"position_m_rms": 0.0005, "seed": 3},
            },
        },
        "environment": {"sound_speed": C},
        "absorption": "none",
        "pings": {"count": 1, "interval": 0.5},
        "platform": {"position": [0.0, 0.0, -20.0], "velocity": [1.0, 0.0, 0.0]},
        "receiver": {"adc": False},
        "scene": [{
            "type": "seafloor",
            "x_range": [-5.0, 5.0],
            "y_range": [20.0, 30.0],
            "density": 0.5,
            "lambert_mu_db": -25.0,
        }],
    }
    res_sas = run_scenario(sas_cfg)
    assert len(res_sas.records) == 1
    assert np.allclose(res_sas.records[0].calibration.position_offset, 0.0, atol=0.0)


@pytest.mark.parametrize("gain_db_rms,phase_deg_rms,position_m_rms", [
    (1.5, 15.0, 0.0),
    (0.0, 0.0, 0.0004),
])
def test_fls_far_sidelobe_floor_matches_theory(gain_db_rms, phase_deg_rms, position_m_rms):
    """Mean far-sidelobe power of a formed FLS beam relative to the mainlobe matches
    (sigma_g^2 + sigma_phi^2) / N (with sigma_phi = k * sigma_p for position error)."""
    scene = Scene().add_points([[100.0, 0.0, 0.0]], target_strength_db=0.0)
    bearings = np.radians(np.linspace(-55.0, 55.0, 221))
    far = np.abs(np.degrees(bearings)) >= 25.0

    # Baseline ideal beam pattern (rectangular window so theoretical floor is (sigma_g^2 + sigma_phi^2)/N).
    sonar_ideal = _fls_narrowband()
    r_ideal = simulate_ping(sonar_ideal, make_pose(), scene, environment={"sound_speed": C},
                            absorption_model="none", adc=False)
    img_ideal = np.abs(recon.fan_image([r_ideal], [100.0], bearings, window="rect", stop_and_hop=True).image[0])
    peak_ideal = float(img_ideal.max())
    p_ideal_far = (img_ideal[far] / peak_ideal) ** 2

    n_el = sonar_ideal.n_elements
    n_seeds = 10
    excess_ratios = []
    for seed in range(100, 100 + n_seeds):
        sonar = _fls_narrowband({
            "receive": {
                "element_errors": {
                    "gain_db_rms": gain_db_rms,
                    "phase_deg_rms": phase_deg_rms,
                    "position_m_rms": position_m_rms,
                    "seed": seed,
                }
            }
        })
        rec = simulate_ping(sonar, make_pose(), scene, environment={"sound_speed": C},
                            absorption_model="none", adc=False)
        img = np.abs(recon.fan_image([rec], [100.0], bearings, window="rect", stop_and_hop=True).image[0])
        p_rel = (img[far] / peak_ideal) ** 2
        excess_ratios.append(float(np.mean(p_rel - p_ideal_far)))

    measured = float(np.mean(excess_ratios))
    sigma_g = np.log(10.0) / 20.0 * gain_db_rms
    lam = C / sonar_ideal.center_frequency
    sigma_phi = np.hypot(np.radians(phase_deg_rms), 2.0 * np.pi / lam * position_m_rms)
    theory = (sigma_g ** 2 + sigma_phi ** 2) / n_el
    assert measured == pytest.approx(theory, rel=0.30)


def test_calibration_estimator_recovers_injected_gain_and_phase():
    target = np.array([100.0, 0.0, 0.0])
    scene = Scene().add_points([target], target_strength_db=20.0)
    err_cfg = {"gain_db_rms": 1.2, "phase_deg_rms": 15.0, "seed": 21}
    sonar = _fls_narrowband({"receive": {"element_errors": err_cfg}})

    from gpusonar.sim import receiver
    truth = receiver.draw_element_errors(sonar.n_elements, sonar)
    assert truth is not None

    rec = simulate_ping(sonar, make_pose(), scene, environment={"sound_speed": C},
                        absorption_model="none", adc=False)
    est = calibrate.estimate_element_gain_phase(rec, target)

    gain_true = truth["gain"] / truth["gain"].mean()
    phase_true = truth["phase"] - truth["phase"].mean()
    assert np.abs(20.0 * np.log10(est.gain / gain_true)).max() < 0.05
    assert np.degrees(np.abs(est.phase - phase_true)).max() < 0.5
    assert est.gain_db_rms == pytest.approx(float(np.std(20.0 * np.log10(gain_true), ddof=1)), abs=0.05)
    assert est.phase_deg_rms == pytest.approx(float(np.std(np.degrees(phase_true), ddof=1)), abs=0.5)

    # Multi-ping stationary sphere (2 pings with mild noise) also recovers gain/phase.
    recs = [
        simulate_ping(sonar, make_pose(), scene, environment={"sound_speed": C},
                      absorption_model="none", adc=False, noise_rms=1e-4, rng=np.random.default_rng(s))
        for s in (1, 2, 3)
    ]
    est_multi = calibrate.estimate_element_gain_phase(recs, target)
    assert np.abs(20.0 * np.log10(est_multi.gain / gain_true)).max() < 0.05
    assert np.degrees(np.abs(est_multi.phase - phase_true)).max() < 0.5

    # Applying the fitted calibration suppresses the raised sidelobe floor.
    bearings = np.radians(np.linspace(-55.0, 55.0, 221))
    far = np.abs(np.degrees(bearings)) >= 25.0
    raw_pattern = np.abs(recon.fan_image([rec.copy()], [100.0], bearings, window="hann", stop_and_hop=True).image[0])
    cal_rec = rec.copy()
    recon.prepare([cal_rec])
    calibrate.store_calibration(cal_rec, est)
    core.apply_calibration(cal_rec)
    cal_pattern = np.abs(recon.fan_image([cal_rec], [100.0], bearings, window="hann", stop_and_hop=True).image[0])
    assert float(np.mean(cal_pattern[far] ** 2)) < 0.05 * float(np.mean(raw_pattern[far] ** 2))


def test_engine_parity_cpp_vs_numpy():
    from gpusonar.sim import engine as _engine
    if not _engine.HAVE_CPP:
        pytest.skip("C++ simulator not built")

    scene = Scene().add_points([[80.0, 10.0, 0.0]], target_strength_db=0.0)
    sonar = SonarModel.load("fls_120k", {
        "array": {"count": 16},
        "transmit": {
            "waveform": {
                "type": "sampled",
                "source": "lfm",
                "f_start": 110.0e+3,
                "f_stop": 130.0e+3,
                "duration": 5.0e-3,
            }
        },
        "receive": {
            "window": {"range": [60.0, 100.0]},
            "element_errors": {
                "gain_db_rms": 1.0,
                "phase_deg_rms": 12.0,
                "position_m_rms": 0.001,
                "seed": 9,
            },
        },
    })
    r_cpp = simulate_ping(sonar, make_pose(), scene, environment={"sound_speed": C},
                          absorption_model="none", adc=False, engine="cpp")
    r_np = simulate_ping(sonar, make_pose(), scene, environment={"sound_speed": C},
                         absorption_model="none", adc=False, engine="numpy")

    assert np.array_equal(r_cpp.rx_positions(), r_np.rx_positions())
    peak = float(np.max(np.abs(r_cpp.samples.array)))
    assert peak > 0.0
    assert np.allclose(r_cpp.samples.array, r_np.samples.array, rtol=1e-4, atol=1e-5 * peak)
