"""Ambient noise by component, band levels and ship source levels (gpusonar/ambient.py; sonar-z5oc).

Closed forms and limits only; no number a paper reports is asserted here. Sources: the tree's Wenz fit (sim/noise.py,
Coates 1990 via three open copies), the image model of lloyd.py (ours, textbook), Wales and Heitmeyer (2002) as
sim/sources.py has it (via secondary), the base-10 decidecade definition (ours; the standards not read).
"""

from __future__ import annotations

import numpy as np
import pytest

from gpusonar import ambient
from gpusonar.sim import noise, sources
from gpusonar.sim.simulator import _noise_spectrum

F = np.geomspace(1.0, 1.0e6, 61)


def test_default_is_the_wenz_function_bit_for_bit():
    assert np.array_equal(ambient.ambient_spectrum_db(F, 7.0, 0.3), noise.wenz_spectrum_db(F, 7.0, 0.3))
    assert np.allclose(ambient.ambient_spectrum_db(F, 7.0, 0.3, include=ambient.COMPONENTS), noise.wenz_spectrum_db(F, 7.0, 0.3), atol=1e-12)
    # the simulator's default spectrum is untouched; the opt-in keys reach the new path
    assert np.array_equal(_noise_spectrum({"wind_speed": 7.0, "shipping": 0.3})(F), noise.wenz_spectrum_db(F, 7.0, 0.3))
    got = _noise_spectrum({"wind_speed": 7.0, "shipping": 0.3, "components": ["wind", "thermal"]})(F)
    parts = ambient.components_db(F, 7.0, 0.3)
    assert np.allclose(got, 10 * np.log10(10 ** (parts["wind"] / 10) + 10 ** (parts["thermal"] / 10)))


def test_components_and_extra_terms_sum_in_power():
    one = ambient.ambient_spectrum_db(F, 5.0, 0.5, include=["wind"])
    assert np.allclose(one, ambient.components_db(F, 5.0, 0.5)["wind"])
    flat = lambda f: np.full_like(np.asarray(f, float), 60.0)      # noqa: E731
    both = ambient.ambient_spectrum_db(F, 5.0, 0.5, include=["wind"], extra=[flat])
    assert np.allclose(both, 10 * np.log10(10 ** (one / 10) + 1e6))
    with pytest.raises(ValueError, match="rain"):
        ambient.ambient_spectrum_db(F, include=["rain"])
    cfg = {"wind_speed": 5.0, "shipping": 0.5, "components": [], "extra": [{"frequency_hz": [1e3, 1e4], "level_db": [50.0, 40.0]}]}
    s = ambient.spectrum_from_config(cfg)
    assert s(np.array([1e3, np.sqrt(1e7), 1e4])) == pytest.approx([50.0, 45.0, 40.0])     # linear in log f


def test_decidecade_bands_and_band_levels_closed_forms():
    fc, lo, hi = ambient.decidecade_bands(100.0, 1000.0)
    assert len(fc) == 11 and fc[0] == pytest.approx(100.0) and fc[-1] == pytest.approx(1000.0)
    assert np.allclose(hi / lo, 10 ** 0.1) and np.allclose(hi - lo, fc * (10 ** 0.05 - 10 ** -0.05))
    assert np.allclose(lo[1:], hi[:-1])                                  # contiguous
    flat = lambda f: np.full_like(np.asarray(f, float), 50.0)     # noqa: E731
    assert ambient.band_level_db(flat, lo[3], hi[3]) == pytest.approx(50.0 + 10 * np.log10(hi[3] - lo[3]), abs=1e-9)
    assert ambient.band_spectrum_level_db(flat, 1e3, 2e3) == pytest.approx(50.0, abs=1e-9)
    # S = 1/f^2 (in uPa^2/Hz): integral from a to b is 1/a - 1/b
    inv2 = lambda f: -20 * np.log10(np.asarray(f, float))         # noqa: E731
    assert ambient.band_level_db(inv2, 100.0, 200.0, n=4001) == pytest.approx(10 * np.log10(1 / 100 - 1 / 200), abs=1e-4)


def test_merchant_ship_spectrum_is_the_trees():
    assert np.array_equal(ambient.merchant_ship_spectrum_db(F), sources.wales_heitmeyer_spectrum_db(F))
    assert ambient.merchant_ship_spectrum_db(100.0, 3.0) == pytest.approx(sources.wales_heitmeyer_spectrum_db(100.0) + 3.0)


def test_surface_image_gain_closed_forms_and_limits():
    c, zs, zh, r = 1500.0, 5.0, 100.0, 400.0
    rd, rs = np.hypot(r, zh - zs), np.hypot(r, zh + zs)
    m = rd / rs
    for f in (50.0, 700.0, 3000.0):
        k = 2 * np.pi * f / c
        exact = 1 + m**2 - 2 * m * np.cos(k * (rs - rd))
        assert ambient.surface_image_gain_db(f, zs, [zh], r, c) == pytest.approx(10 * np.log10(exact), abs=1e-9)
    # many wavelengths of path difference averaged over a band: the incoherent sum 1 + m^2 (about +3 dB)
    hi = ambient.surface_image_gain_db(20.0e3, zs, [zh], r, c, n_per_band=401, band_fraction=0.5)
    assert hi == pytest.approx(10 * np.log10(1 + m**2), abs=0.05)
    # low frequency: a dipole, |H|^2 -> (2 k zs zh / R_d)^2 when R >> depths
    f, R = 2.0, 5000.0
    k, rd = 2 * np.pi * f / c, np.hypot(R, zh - zs)
    lo = ambient.surface_image_gain_db(f, zs, [zh], R, c)
    assert lo == pytest.approx(20 * np.log10(2 * k * zs * zh / rd), abs=0.05)
    # SL = RNL - gain, hydrophones averaged in power
    sl = ambient.monopole_source_level_db(150.0, 700.0, zs, [50.0, 100.0], r, c)
    g = [10 ** (ambient.surface_image_gain_db(700.0, zs, [z], r, c) / 10) for z in (50.0, 100.0)]
    assert sl == pytest.approx(150.0 - 10 * np.log10(np.mean(g)), abs=1e-9)


def test_ship_noise_at_a_receiver_spherical():
    got = ambient.ship_noise_at_receiver(F, [{"range_m": 1000.0}, {"range_m": 1000.0}])
    assert np.allclose(got, sources.wales_heitmeyer_spectrum_db(F) - 60.0 + 10 * np.log10(2.0))


def test_ship_signature_takes_a_source_spectrum_table_opt_in():
    base = {"speed_kts": 12.0, "length_m": 120.0}
    default = sources.ship_cavitation_psd_db(dict(base))(np.array([1000.0]))
    want = sources.wales_heitmeyer_spectrum_db(1000.0) + sources.ross_cavitation_offset_db(12.0, 120.0)
    assert default[0] == pytest.approx(want)                              # unchanged without the key
    sig = dict(base, source_spectrum_db=[[100.0, 160.0], [10000.0, 120.0]], level_offset_db=2.0, cavitation_band=[50.0, 20.0e+3])
    sources._prepare_ship_signature(sig, np.random.default_rng(0))
    psd = sources.ship_cavitation_psd_db(sig)(np.array([100.0, 1000.0, 10000.0, 30000.0]))
    assert psd[:3] == pytest.approx([162.0, 142.0, 122.0]) and psd[3] == -np.inf    # log-f linear; outside the band -inf
    with pytest.raises(ValueError, match="source_spectrum_db"):
        sources._prepare_ship_signature(dict(base, source_spectrum_db=[[100.0, 1.0]]), np.random.default_rng(0))
