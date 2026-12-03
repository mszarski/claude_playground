"""Recompute the physics numbers that the 2026-12-03 audit corrected in the documents, and hold the documents to them.

Each test derives a number from first principles or from a repository function and checks that the document states it
(the corrected text: docs/POPOTO_PHYSICS_PRIMER.md, docs/PHYSICS_NOTES.md, docs/FLS_3D_DESIGN.md, docs/METAL.md). Fast:
NumPy only, no oracles, no figures.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from gpusonar import acoustics, buildspec

ROOT = Path(__file__).resolve().parents[2]
PRIMER = (ROOT / "docs" / "POPOTO_PHYSICS_PRIMER.md").read_text(encoding="utf-8")
NOTES = (ROOT / "docs" / "PHYSICS_NOTES.md").read_text(encoding="utf-8")
FLS3D = (ROOT / "docs" / "FLS_3D_DESIGN.md").read_text(encoding="utf-8")
METAL = (ROOT / "docs" / "METAL.md").read_text(encoding="utf-8")
C = 1500.0
ROWS_UP = np.array([0.0, 0.55, 1.50])          # popoto_face_3x32 rows [-0.75, -0.20, +0.75] m, measured from the bottom row


def _fwhm_deg(z, lam):
    """-3 dB width (deg) of the array factor of points at heights z (m) about broadside."""
    s = np.linspace(0.0, 0.2, 200001)
    p = np.abs(np.exp(2j * np.pi / lam * np.outer(s, z)).sum(axis=1)) ** 2 / len(z) ** 2
    return 2.0 * math.degrees(math.asin(s[np.argmax(p < 0.5)]))


def test_three_row_vertical_beamwidth_is_the_array_factor_not_0886_lambda_over_l():
    # Primer Sec. 3.1, Sec. 5.2, table 7.1, worked example 3 (item 1 of the audit)
    lam = C / 5000.0
    fwhm = _fwhm_deg(ROWS_UP, lam)
    assert fwhm == pytest.approx(7.03, abs=0.02)
    assert math.degrees(0.886 * lam / 1.5) == pytest.approx(10.15, abs=0.01)     # the continuous-aperture number it replaced
    assert 2.0 * 12000.0 * math.tan(math.radians(fwhm / 2.0)) == pytest.approx(1474.0, abs=5.0)
    assert "**$\\mathbf{7.0^\\circ}$**" in PRIMER and "`1,470 m` FWHM at `12 km`" in PRIMER
    assert _fwhm_deg(np.array([0.0, 1.5]), lam) == pytest.approx(5.73, abs=0.02)   # the 2-row face: table 7.1
    assert "x `5.7°` (two-point array factor" in PRIMER


def test_vernier_rows_narrowband_repeat_near_37_deg_and_band_value():
    # Primer Sec. 3.2 and misconception 5 (item 2): 5 kHz narrowband repeat -0.4 dB near 37 deg; -4.2 dB over 4-6 kHz
    lam = C / 5000.0
    assert [round(b * 0.6 / lam, 2) for b in (0.55, 0.95, 1.50)] == [1.1, 1.9, 3.0]
    th = np.radians(np.linspace(20.0, 60.0, 40001))
    p = np.abs(np.exp(2j * np.pi / lam * np.outer(np.sin(th), ROWS_UP)).sum(axis=1)) ** 2 / 9.0
    k = int(np.argmax(p))
    assert math.degrees(th[k]) == pytest.approx(37.1, abs=0.1)
    assert 10.0 * math.log10(p[k]) == pytest.approx(-0.38, abs=0.01)
    heights = [-0.75, -0.20, 0.75]
    assert buildspec.second_lobe_db(heights, 10.0, 5000.0, 5000.0) == pytest.approx(-0.38, abs=0.01)
    assert max(buildspec.second_lobe_db(heights, a, 4000.0, 6000.0) for a in (0.0, 10.0, 20.0)) == pytest.approx(-4.20, abs=0.01)
    assert "only `0.4 dB` below the main lobe" in PRIMER and "**`-4.20 dB`**" in PRIMER


def test_caustic_intensity_grows_3p3_db_per_decade():
    # Primer Sec. 4.2 (item 3): amplitude ~ (kL)^(1/6) -> intensity ~ f^(1/3)
    assert 20.0 * math.log10(10.0 ** (1.0 / 6.0)) == pytest.approx(3.33, abs=0.01)
    assert "**`+3.3 dB` per decade**" in PRIMER


def test_quarter_cycle_rotated_arrival_costs_a_real_correlator_0p14_db():
    # Primer Sec. 4.2 item 3 (item 4): w1 = -sinc(Bt) sin(2 pi fc t), fc / B = 2.5
    b, fc = 2000.0, 5000.0
    t = np.linspace(-2e-3, 2e-3, 400001)
    w1 = np.sinc(b * t) * np.sin(2.0 * np.pi * fc * t)
    k = int(np.argmax(np.abs(w1)))
    assert -20.0 * math.log10(abs(w1[k])) == pytest.approx(0.14, abs=0.01)
    assert abs(t[k]) * 1e6 == pytest.approx(49.3, abs=0.2)
    assert C * abs(t[k]) / 2.0 * 100.0 == pytest.approx(3.7, abs=0.05)
    assert "**`0.14 dB`**" in PRIMER and "**`49 µs`** (`3.7 cm`" in PRIMER


def test_refraction_offset_is_half_bend_times_range():
    # Primer Sec. 4.1 item 3 and misconception 9 (item 5): dz = (g / 2c) R^2 = (1/2) dtheta R
    r = 12000.0
    assert 0.5 * math.radians(0.4) * r == pytest.approx(41.9, abs=0.1)
    assert math.degrees(2.0 * 149.0 / r) == pytest.approx(1.42, abs=0.01)
    assert 0.5 * 0.017 / C * r ** 2 == pytest.approx(816.0, abs=0.5)
    assert 0.5 * 0.017 / C * 1500.0 ** 2 == pytest.approx(12.75, abs=0.01)
    g04 = math.radians(0.4) * C / r
    assert 0.5 * g04 / C * 1500.0 ** 2 == pytest.approx(0.65, abs=0.01)
    assert "moves the ray `42 m`; `149 m` needs `1.4°`" in PRIMER
    assert "would give `816 m` at `12 km` and `13 m` at `1.5 km`" in PRIMER


def test_absorption_and_the_worked_examples_that_use_it():
    # Primer Sec. 5.2 and 7.2 (item 6): Francois-Garrison at 5 kHz, 35 PSU, 200 m
    a10 = 1e3 * float(acoustics.absorption_francois_garrison(5000.0, 10.0, 35.0, 200.0))
    a8 = 1e3 * float(acoustics.absorption_francois_garrison(5000.0, 8.0, 35.0, 200.0))
    assert round(a10, 2) == 0.32 and round(a8, 2) == 0.33
    assert 2 * 12 * a10 == pytest.approx(7.6, abs=0.05) and 2 * 12 * a8 == pytest.approx(7.9, abs=0.05)
    assert "`0.32 dB/km` at `10 °C`" in PRIMER and "**`7.6–7.9 dB`**" in PRIMER
    tl6 = round(20.0 * math.log10(6000.0) + 0.32 * 6.0, 1)
    tl12 = round(20.0 * math.log10(12000.0) + 0.32 * 12.0, 1)
    assert (tl6, tl12) == (77.5, 85.4)
    snr6 = 197.0 - 2 * tl6 + 10.0 - 54.4 + 15.1 + 3.0
    snr12 = 197.0 - 2 * tl12 + 25.0 - 54.4 + 15.1 + 3.0
    assert round(snr6, 1) == 15.7 and round(snr12, 1) == 14.9 and round(snr12 - (61.3 - 54.4), 1) == 8.0
    assert "\\mathbf{+15.7\\text{ dB}}" in PRIMER and "\\mathbf{+14.9\\text{ dB}}" in PRIMER and "(`+8.0 dB` noise-only" in PRIMER


def test_mackenzie_temperature_and_salinity_slopes():
    # Primer Sec. 4 (item 7)
    def dcdt(t):
        return acoustics.sound_speed(t + 0.5, 35.0, 0.0) - acoustics.sound_speed(t - 0.5, 35.0, 0.0)
    assert [round(dcdt(t), 2) for t in (0.0, 10.0, 20.0)] == [4.59, 3.6, 2.75]
    assert "**`+4.6 m/s per +1 °C` near `0 °C`, `+3.6` at `10 °C`, `+2.75` at `20 °C`**" in PRIMER


def test_duct_critical_angle_for_ownship_at_25_m():
    # Primer Sec. 4.1 item 2 (item 20): Panel C1 duct [0, 80] m, 1500 -> 1501.36 m/s, ownship 25 m
    c_own = 1500.0 + 1.36 * 25.0 / 80.0
    assert math.degrees(math.acos(c_own / 1501.36)) == pytest.approx(2.02, abs=0.01)
    assert math.degrees(math.acos(1500.0 / 1501.36)) == pytest.approx(2.44, abs=0.01)
    assert "`|theta| < 2.0°` from an ownship at `25 m`" in PRIMER


def test_lfm_doppler_loss_at_6_m_s_by_direct_correlation():
    # Primer Gotcha 2 (item 20): a time-compressed 2 s 4-6 kHz LFM against its unscaled replica (10 % Tukey)
    fs, t_pulse, f0, bw = 24000.0, 2.0, 4000.0, 2000.0
    t = np.arange(int(t_pulse * fs)) / fs
    w = np.ones_like(t)
    e = int(0.05 * len(t))
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(e) / e))
    w[:e], w[-e:] = ramp, ramp[::-1]

    def chirp(x):
        return np.exp(2j * np.pi * (f0 * x + 0.5 * bw / t_pulse * x * x))

    ref = w * chirp(t)
    losses = []
    for v in (3.0, 6.0):
        g = (1.0 + v / C) / (1.0 - v / C)
        trx = np.arange(int(t_pulse / g * fs)) / fs
        rx = np.interp(g * trx, t, w) * chirp(g * trx) * math.sqrt(g)
        n = 1 << int(math.ceil(math.log2(len(ref) + len(rx)))) + 3
        corr = np.fft.ifft(np.fft.fft(rx, n) * np.conj(np.fft.fft(ref, n)))
        losses.append(20.0 * math.log10(np.abs(corr).max() / np.sum(np.abs(ref) ** 2)))
    assert losses[0] == pytest.approx(-13.2, abs=0.1) and losses[1] == pytest.approx(-16.3, abs=0.1)
    assert "pedestal `-16.3 dB` down (`-13.2 dB` already at `3 m/s`" in PRIMER


def test_kirchhoff_triangle_prefactor_and_taylor_coefficient():
    # PHYSICS_NOTES Sec. 38.1 (items 11, 12) against python/gpusonar/sim/mesh_targets.py
    from gpusonar.sim.mesh_targets import triangle_phase_integral
    rng = np.random.default_rng(3)
    v = rng.normal(size=(3, 3))
    q = rng.normal(size=3)
    q *= 1e-3 / np.linalg.norm(q)          # all vertex phase differences < 1e-2: the Taylor branch
    phi = (v - v.mean(axis=0)) @ q
    area = 0.5 * np.linalg.norm(np.cross(v[1] - v[0], v[2] - v[0]))
    got = triangle_phase_integral(v[0][None], v[1][None], v[2][None], np.array([area]), q)[0] / area

    def moment(k):   # mean of (b . phi)^k over the simplex: k! 2 / (k + 2)! h_k(phi)
        h = sum(phi[0] ** a * phi[1] ** b * phi[2] ** (k - a - b) for a in range(k + 1) for b in range(k + 1 - a))
        return math.factorial(k) * 2.0 / math.factorial(k + 2) * h

    series = 1 + 1j * moment(1) - moment(2) / 2 - 1j * moment(3) / 6 + moment(4) / 24
    s2, s3, s4 = (phi ** 2).sum(), (phi ** 3).sum(), (phi ** 4).sum()
    assert abs(got - series) < 1e-15
    assert abs((1 - s2 / 24 + s4 / 720 - 1j * s3 / 180) - series) < 1e-17
    assert abs((1 - s2 / 24 + s4 / 1440 - 1j * s3 / 180) - series) > 1e-15        # the old printed coefficient is wrong
    assert "I_Delta(q) / A = (1 - S_2 / 24 + S_4 / 720) + i (-S_3 / 180)" in NOTES
    # (i / 4 pi)(q . n) A at broadside, q = 2k: |f| = A / lambda
    k, lam = 2.0 * math.pi / 0.3, 0.3
    assert (2.0 * k) / (4.0 * math.pi) == pytest.approx(1.0 / lam)
    assert "f_Delta(hat(u)_inc, hat(u)_scat) = (+i / (4 pi)) (q . hat(n)) I_Delta(q)," in NOTES


def test_gated_tl_case_geometry_in_notes():
    # PHYSICS_NOTES Sec. 41.2 (item 13): the test's case, and the old case's 4.77 m path difference = 3.18 ms
    d_old = math.hypot(500.0, 70.0) - math.hypot(500.0, 10.0)
    assert d_old == pytest.approx(4.78, abs=0.01) and d_old / C * 1e3 == pytest.approx(3.18, abs=0.01)
    sep = (math.hypot(250.0, 130.0) - math.hypot(250.0, 10.0)) / C
    assert sep * 1e3 == pytest.approx(21.05, abs=0.01)
    assert 20.0 * math.log10(math.hypot(250.0, 10.0)) == pytest.approx(47.966, abs=1e-3)
    assert "the gated PEAK, not the gated energy" in NOTES and "`20 log10 r_direct = 47.966 dB`" in NOTES


def test_fls_330k_3d_horizontal_beamwidth():
    # FLS_3D_DESIGN.md Sec. 3 (item 17): 64 x 2.2 mm at 330 kHz
    lam = C / 330.0e3
    assert math.degrees(0.886 * lam / (64 * 2.2e-3)) == pytest.approx(1.64, abs=0.005)
    assert _fwhm_deg(np.arange(64) * 2.2e-3, lam) == pytest.approx(1.64, abs=0.01)
    assert math.degrees(lam / (64 * 2.2e-3)) == pytest.approx(1.85, abs=0.005)          # what 1.85 deg was
    assert "1.64^\\circ$ (uniform" in FLS3D


@pytest.mark.parametrize("label,range_m,f_max,cycles", [
    ("Popoto face builds", 12700.0, 6000.0, 0.0057),
    ("fls_170k", 450.0, 180.0e3, 0.0054),
    ("sas_minsas120", 200.0, 350.0e3, 0.0052),
    ("fls_750k", 50.0, 850.0e3, 0.0032),
    ("l12_5d", 2.95, 6.25e6, 0.0015),
])
def test_metal_fp32_single_rounding_phase_error(label, range_m, f_max, cycles):
    # METAL.md Sec. 2 (item 18): half the float32 spacing at the longest two-way delay, times the top frequency
    tau = 2.0 * range_m / C
    half = float(np.spacing(np.float32(tau))) / 2.0
    assert f_max * half == pytest.approx(cycles, abs=6e-5)
    assert f"`{cycles}` cycles" in METAL
