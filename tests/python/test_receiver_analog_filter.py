"""Tests for opt-in analogue front-end filter (`receive.analog_filter`), Popoto 4-6 kHz HFM
group-delay / Vernier RC-tolerance sensitivity, and oscillator/IQ/DC impairments
(`receive.impairments`) in `sim/receiver.py`."""

from __future__ import annotations

import numpy as np
import pytest

from gpusonar.sim import Scene, make_pose, receiver as rx, simulate_ping
from gpusonar.sonar import SonarModel


# --- 1. Analytical |H(f)|^2, group delay, and equivalent noise bandwidth ----------------------

def _chebyshev_poly(n: int, x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    inside = ax <= 1.0
    out = np.empty_like(ax, dtype=float)
    out[inside] = np.cos(n * np.arccos(np.clip(x[inside], -1.0, 1.0)))
    out[~inside] = np.cosh(n * np.arccosh(np.maximum(ax[~inside], 1.0)))
    return out


def _reverse_bessel_poly(n: int, s: np.ndarray) -> np.ndarray:
    import math
    total = np.zeros_like(s, dtype=np.complex128)
    for k in range(n + 1):
        coeff = math.factorial(2 * n - k) // ((2 ** (n - k)) * math.factorial(k) * math.factorial(n - k))
        total = total + coeff * (s ** k)
    return total


def test_butterworth_chebyshev1_and_bessel_match_analytical_transfer_group_delay_and_noise_bw():
    fs = 102400.0
    fc = 4000.0
    order = 4
    f = np.linspace(50.0, 20000.0, 800)
    # Pre-warped digital frequency ratio for bilinear transform
    omega_d = np.tan(np.pi * f / fs) / np.tan(np.pi * fc / fs)

    # 1. Butterworth low-pass: |H|^2 == 1 / (1 + Omega^(2 N)) and analytical B_n
    bw_cfg = {"family": "butterworth", "order": order, "btype": "lowpass", "cutoff_hz": fc}
    h_bw = rx.analog_filter_response(bw_cfg, f, fs)
    want_bw_mag2 = 1.0 / (1.0 + omega_d ** (2 * order))
    assert np.allclose(np.abs(h_bw) ** 2, want_bw_mag2, rtol=1e-11, atol=1e-12)

    m_bw = rx.analog_filter_metrics(bw_cfg, fs)
    # Continuous-time Butterworth noise bandwidth: fc * (pi / 2N) / sin(pi / 2N)
    want_bn = fc * (np.pi / (2.0 * order)) / np.sin(np.pi / (2.0 * order))
    assert m_bw["noise_bandwidth_hz"] == pytest.approx(want_bn, rel=2.5e-3)

    # 2. Chebyshev Type-I low-pass: |H|^2 == 1 / (1 + eps^2 T_N^2(Omega))
    ripple_db = 0.8
    eps2 = 10.0 ** (ripple_db / 10.0) - 1.0
    ch_cfg = {"family": "chebyshev1", "order": order, "btype": "lowpass", "cutoff_hz": fc, "ripple_db": ripple_db}
    h_ch = rx.analog_filter_response(ch_cfg, f, fs)
    want_ch_mag2 = 1.0 / (1.0 + eps2 * (_chebyshev_poly(order, omega_d) ** 2))
    assert np.allclose(np.abs(h_ch) ** 2, want_ch_mag2, rtol=1e-10, atol=1e-12)

    # 3. Bessel low-pass (analog=True, norm="delay"): H(s) == theta_N(0) / theta_N(s / wc), maximally flat group delay!
    bs_delay_cfg = {"family": "bessel", "order": order, "btype": "lowpass", "cutoff_hz": fc, "norm": "delay"}
    h_bs_a = rx.analog_filter_response(bs_delay_cfg, f, None, analog=True)
    s_norm = 1j * (f / fc)
    want_bs = _reverse_bessel_poly(order, np.array([0.0j]))[0] / _reverse_bessel_poly(order, s_norm)
    assert np.allclose(np.abs(h_bs_a) ** 2, np.abs(want_bs) ** 2, rtol=1e-11, atol=1e-12)
    # At DC (f -> 0), delay-normalized Thompson-Bessel group delay is exact 1 / (2 pi fc)!
    tg_bs_dc = rx.analog_filter_group_delay(bs_delay_cfg, 1.0, None, analog=True)
    assert tg_bs_dc == pytest.approx(1.0 / (2.0 * np.pi * fc), rel=1e-6)

    # Compare group-delay flatness across the passband [10 Hz, 0.98 * fc] up to the band edge:
    # Bessel (maximally flat) << Butterworth << Chebyshev-I (band-edge pole cluster dispersion)
    bs_cfg = {"family": "bessel", "order": order, "btype": "lowpass", "cutoff_hz": fc, "norm": "phase"}
    band = (10.0, 0.98 * fc)
    m_bs_band = rx.analog_filter_metrics(bs_cfg, fs, band_hz=band)
    m_bw_band = rx.analog_filter_metrics(bw_cfg, fs, band_hz=band)
    m_ch_band = rx.analog_filter_metrics(ch_cfg, fs, band_hz=band)
    assert m_bs_band["group_delay_spread_s"] < 0.40 * m_bw_band["group_delay_spread_s"]
    assert m_bs_band["group_delay_spread_s"] < 0.12 * m_ch_band["group_delay_spread_s"]
    assert m_bw_band["group_delay_spread_s"] < 0.35 * m_ch_band["group_delay_spread_s"]


def test_real_passband_and_complex_baseband_asymmetric_highpass_filtering_agree():
    fs_rf = 102400.0
    fs_bb = 8000.0
    fc = 5000.0
    hp_cfg = {"family": "butterworth", "order": 4, "btype": "highpass", "cutoff_hz": 2500.0}

    # Test an off-centre tone at 4100 Hz (f_bb = -900 Hz) where the 2.5 kHz high-pass has asymmetric roll-off & phase
    f_tone = 4100.0
    dur = 0.08
    t_rf = np.arange(int(round(dur * fs_rf))) / fs_rf
    t_bb = np.arange(int(round(dur * fs_bb))) / fs_bb

    x_rf = np.cos(2.0 * np.pi * f_tone * t_rf)
    y_rf = rx.apply_analog_filter(None, x_rf, hp_cfg, sample_rate=fs_rf, center_frequency=fc)

    x_bb = np.exp(1j * 2.0 * np.pi * (f_tone - fc) * t_bb)
    y_bb = rx.apply_analog_filter(None, x_bb, hp_cfg, sample_rate=fs_bb, center_frequency=fc)

    h_analog = rx.analog_filter_response(hp_cfg, np.array([f_tone]), None, analog=True)[0]
    h_digital = rx.analog_filter_response(hp_cfg, np.array([f_tone]), fs_rf, analog=False)[0]
    # Measure steady-state complex gain in the middle of the burst
    mid_bb = slice(len(t_bb) // 3, 2 * len(t_bb) // 3)
    gain_bb = np.mean(y_bb[mid_bb] / x_bb[mid_bb])
    assert gain_bb == pytest.approx(h_analog, rel=2e-3)

    mid_rf = slice(len(t_rf) // 3, 2 * len(t_rf) // 3)
    t_m = t_rf[mid_rf]
    basis = np.column_stack([np.cos(2.0 * np.pi * f_tone * t_m), -np.sin(2.0 * np.pi * f_tone * t_m)])
    re_c, im_c = np.linalg.lstsq(basis, y_rf[mid_rf], rcond=None)[0]
    gain_rf = complex(re_c, im_c)
    assert gain_rf == pytest.approx(h_digital, rel=2e-3)
    assert abs(gain_rf) == pytest.approx(abs(h_analog), rel=3e-3)
    # Bilinear frequency warping at 4.1 kHz / 102.4 kHz is ~0.0066 rad (0.38 deg)
    assert abs(np.angle(gain_rf / gain_bb)) < 0.01


# --- 2. Popoto 4-6 kHz 2 s HFM sensitivity & 3-row Vernier RC tolerance ----------------------

def test_popoto_4_6khz_2s_hfm_sensitivity_nominal_100hz_vs_out_of_spec_3p8khz():
    # 1. Shipped 100 Hz AC coupling corner: < 0.02 dB HFM loss, < 1 cm range shift, tiny Vernier bias
    nom = rx.popoto_hfm_filter_sensitivity(
        {"family": "butterworth", "order": 2, "btype": "highpass", "cutoff_hz": 100.0},
        rc_tolerance_frac=0.05,
    )
    assert abs(nom["mf_peak_loss_db"]) < 0.02
    assert nom["start_droop_db"] < 0.005
    assert abs(nom["range_bias_m"]) < 0.01                      # < 1 cm!
    assert abs(nom["vernier_elevation_bias_deg"]) < 0.02

    # 2. Out-of-spec 3.8 kHz Chebyshev-I high-pass (ripple 1.5 dB, order 4):
    # droops 4 kHz start, shifts range by group delay (> 8 cm), and 5% RC tolerance biases 3-row Vernier elevation!
    bad_cfg = {
        "family": "chebyshev1",
        "order": 4,
        "btype": "highpass",
        "cutoff_hz": 3800.0,
        "ripple_db": 1.5,
    }
    bad = rx.popoto_hfm_filter_sensitivity(bad_cfg, rc_tolerance_frac=0.05)
    assert bad["start_droop_db"] > 0.14 and bad["start_droop_db"] > 500.0 * max(nom["start_droop_db"], 1e-6)
    assert bad["mf_peak_loss_db"] > 0.15
    assert bad["range_bias_m"] > 0.08                          # > 8 cm positive range delay (~90x nominal)!
    assert bad["vernier_phase_spread_deg"] > 15.0
    assert abs(bad["vernier_elevation_bias_deg"]) > 0.25       # > 5x the 0.05 deg sync budget!

    # Group-delay compensation removes the bulk range bias!
    comp = rx.popoto_hfm_filter_sensitivity({**bad_cfg, "compensate_group_delay": True}, rc_tolerance_frac=0.05)
    assert abs(comp["range_bias_m"]) < 0.35 * bad["range_bias_m"]


# --- 3. Quadrature I/Q IRR, oscillator phase noise, DC offset & physical chain order ----------

@pytest.mark.parametrize("gain_db,phase_deg", [
    (0.5, 0.0),
    (0.0, 3.0),
    (1.2, -4.5),
    (-0.8, 2.5),
    (2.0, 6.0),
])
def test_iq_imbalance_image_rejection_matches_closed_form_irr_within_0p1db(gain_db, phase_deg):
    n = 4096
    k_bin = 317                                                # exact integer FFT cycle -> zero spectral leakage
    z = np.exp(1j * 2.0 * np.pi * k_bin * np.arange(n) / n)
    cfg = {"iq_gain_imbalance_db": gain_db, "iq_phase_imbalance_deg": phase_deg}
    y = rx.apply_impairments(None, z, cfg)
    spec = np.fft.fft(y)
    p_sig = float(np.abs(spec[k_bin]) ** 2)
    p_img = float(np.abs(spec[-k_bin]) ** 2)
    measured_irr_db = 10.0 * np.log10(p_sig / p_img)
    expected_irr_db = rx.iq_image_rejection_db(gain_db, phase_deg)
    assert measured_irr_db == pytest.approx(expected_irr_db, abs=0.01)


def test_phase_noise_lo_error_dc_offset_and_zero_default_drift():
    # Common-LO phase error rotates all channels identically within each ping and has the requested RMS across pings
    z = np.ones((4, 64), dtype=np.complex128)
    lo_rng = np.random.default_rng(11)
    lo_draws = []
    for _ in range(250):
        y_lo = rx.apply_impairments(None, z, {"lo_phase_error_deg_rms": 12.0}, rng=lo_rng)
        assert np.allclose(y_lo[0], y_lo[1]) and np.allclose(np.abs(y_lo), 1.0)
        lo_draws.append(np.degrees(np.angle(y_lo[0, 0])))
    assert np.std(lo_draws) == pytest.approx(12.0, rel=0.1)

    z_long = np.ones((4, 8000), dtype=np.complex128)
    y_pn = rx.apply_impairments(None, z_long, {"phase_noise_deg_rms": 4.0, "dc_offset": [0.12, -0.05]},
                                rng=np.random.default_rng(12))
    centered = y_pn - (0.12 - 0.05j)
    phases = np.degrees(np.angle(centered))
    assert phases.std() == pytest.approx(4.0, rel=0.05)
    assert np.corrcoef(phases[0], phases[1])[0, 1] == pytest.approx(0.0, abs=0.05)

    # Real passband rejects complex IQ imbalance cleanly
    with pytest.raises(ValueError, match="complex baseband"):
        rx.apply_impairments(None, np.ones((2, 64), dtype=np.float32), {"iq_gain_imbalance_db": 0.5})

    # End-to-end simulate_ping: absent or enabled=False leaves records 100% bit-identical;
    # active analog_filter + impairments + ADC executes in physical order before ADC quantisation!
    scene = Scene().add_points([[10.0, 50.0, 10.0]], target_strength_db=0.0)
    plain = SonarModel.load("popoto_long_range_3row", {
        "array": {"count": 4},
        "transmit": {"waveform": {"duration": 0.01}},
        "receive": {"window": {"range": [30.0, 70.0]}},
    })
    disabled = SonarModel.load("popoto_long_range_3row", {
        "array": {"count": 4},
        "transmit": {"waveform": {"duration": 0.01}},
        "receive": {
            "window": {"range": [30.0, 70.0]},
            "analog_filter": {"enabled": False, "cutoff_hz": 100.0},
            "impairments": {"enabled": False, "dc_offset": 0.5},
        },
    })
    r_plain = simulate_ping(plain, make_pose(position=(0.0, 0.0, 10.0)), scene,
                            adc=True, noise_rms=1e-4, rng=np.random.default_rng(9))
    r_dis = simulate_ping(disabled, make_pose(position=(0.0, 0.0, 10.0)), scene,
                          adc=True, noise_rms=1e-4, rng=np.random.default_rng(9))
    assert np.array_equal(r_plain.samples.array, r_dis.samples.array)

    # Active DC offset + bandpass filter quantised onto exact ADC steps
    active = SonarModel.load("popoto_long_range_3row", {
        "array": {"count": 4},
        "transmit": {"waveform": {"duration": 0.01}},
        "receive": {
            "window": {"range": [30.0, 70.0]},
            "analog_filter": {"family": "butterworth", "order": 4, "btype": "bandpass", "cutoff_hz": [3500.0, 6500.0]},
            "impairments": {"phase_noise_deg_rms": 1.5, "dc_offset": 0.25},
        },
    })
    r_act = simulate_ping(active, make_pose(position=(0.0, 0.0, 10.0)), scene,
                          adc=True, noise_rms=1e-4, rng=np.random.default_rng(9))
    step = r_act.samples.storage_scale
    assert step > 0.0
    assert float(r_act.samples.array.mean()) == pytest.approx(0.25, abs=5e-3)
    # Because impairments ran BEFORE apply_adc, every sample is an exact integer multiple of `step`!
    ratios = r_act.samples.array / step
    assert np.allclose(ratios, np.rint(ratios), atol=1e-4)

    # Invalid keys in SonarModel.load fail immediately
    with pytest.raises(ValueError, match="unknown keys"):
        SonarModel.load("popoto_long_range_3row", {"receive": {"analog_filter": {"cutoff_hz": 100.0, "bogus": 1}}})
    with pytest.raises(ValueError, match="unknown keys"):
        SonarModel.load("popoto_long_range_3row", {"receive": {"impairments": {"bogus": 1}}})
