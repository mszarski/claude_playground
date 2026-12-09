"""Rain noise of Ma, Nystuen and Lien (2005), J. Acoust. Soc. Am. 117 (6), 3555-3565 (sonar-z25q; sim/noise.py), opt-in
through `receiver.ambient_noise.rain_rate_mm_hr`. Coefficients typed again here from the owner's copy (Table IV, p. 3562;
Table V, p. 3564; eqs. (4)-(8), p. 3561), independently of sim/noise.py. Reading note:
docs/references/rain_noise_ma_nystuen_lien_2005.md."""

import math
import warnings

import numpy as np
import pytest

from gpusonar.sim import noise as nz
from gpusonar.sim.simulator import _noise_spectrum, run_scenario

# Table IV (a)-(e) at 10-20 mm/h, 0-2 m/s and at 100-200 mm/h, 8-10 m/s; Table V
SPOT = {(0, 2): (15.0699, 13.1704, 0.3923, 0.3681, -1.0219), (4, 7): (2.0665, -0.5385, 0.2759, 1.3694, -0.4957)}
TABLE_V = (3.096, 7.210, 13.480, 24.259, 38.801, 59.560, 79.344, 126.086)


def test_printed_relations_and_coefficients():
    # eq. (7) is the inverse of eq. (5): dBR = (SPL_5kHz - 42.4) / 15.4, dBR = 10 log10 R
    for r in (2.0, 7.0, 50.0, 200.0):
        spl5 = float(nz.ma_rain_1_10khz_db(5.0, r))
        assert 10.0 * math.log10(r) == pytest.approx(10.0 * (spl5 - 42.4) / 15.4, abs=1e-12)
        assert spl5 == pytest.approx(15.4 * math.log10(r) + 42.4, abs=1e-12)
        # eq. (8): the slope over a decade
        assert float(nz.ma_rain_1_10khz_db(10.0, r) - nz.ma_rain_1_10khz_db(1.0, r)) == pytest.approx(8.33 * math.log10(r) - 14.3, abs=1e-12)
    # eq. (4) is the inverse of Vagle's eq. (2): U = [10^(SPL_8kHz / 20) + 104.5] / 53.91; eq. (3) slope -15.7 dB/decade
    for u in (3.0, 8.0, 14.0):
        spl8 = float(nz.ma_wind_db(8.0, u))
        assert (10.0 ** (spl8 / 20.0) + 104.5) / 53.91 == pytest.approx(u, rel=1e-12)
        assert float(nz.ma_wind_db(10.0, u) - nz.ma_wind_db(1.0, u)) == pytest.approx(-15.7, abs=1e-12)
    for (iw, ib), (la, llc, hc, ls, hs) in SPOT.items():
        t = nz.MA2005_TABLE_IV
        assert (t["log_a"][iw][ib], t["log_lc"][iw][ib], t["hc"][iw][ib], t["lslope"][iw][ib], t["hslope"][iw][ib]) == (la, llc, hc, ls, hs)
        # eq. (10) at f = f0 = 15.5 kHz: A / ((1 + lc) (1 + hc)), base-10 logs
        u, r = (1.0, 15.0) if iw == 0 else (9.0, 150.0)
        assert float(nz.ma_rain_10_50khz_db(15.5, r, u)) == pytest.approx(10.0**la / ((1.0 + 10.0**llc) * (1.0 + hc)), rel=1e-12)
    assert nz.MA2005_EQUIVALENT_RATE == TABLE_V and nz.MA2005_F0_KHZ == 15.5
    assert nz.MA2005_TABLE_IV["log_a"][5][0] is None                      # printed "..." (2-5 mm/h, 10-12 m/s)


def test_levels_are_in_the_papers_range_and_the_two_bands_meet_at_10_khz():
    """Every cell of Table IV but one, used at 10 kHz, lies within 2.5 dB of eqs. (6)-(8) at its bin's Table V equivalent
    rate (the paper's reason for those rates, Sec. V.E; measured worst 1.9 dB, ours). The one exception is the suspect cell
    (50-70 mm/h, 6-8 m/s): 16.96 dB low (warned). Levels 1-50 kHz are 38-80 dB (measured 40.0-76.0 dB at 1-50 kHz; Figs. 7, 10 and 11 span about 42-76 dB, read from figure)."""
    worst = 0.0
    for iw, u in enumerate((1.0, 3.0, 5.0, 7.0, 9.0, 11.0)):
        for ib, r in enumerate((3.0, 7.0, 15.0, 25.0, 40.0, 60.0, 85.0, 150.0)):
            if iw == 5 and ib == 0:
                continue
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                hi = float(nz.ma_rain_10_50khz_db(10.0, r, u))
            lo = float(nz.ma_rain_1_10khz_db(10.0, TABLE_V[ib]))
            if (iw, ib) == (3, 5):
                assert any(issubclass(x.category, nz.RainNoiseSuspectWarning) for x in w)
                assert lo - hi == pytest.approx(16.96, abs=0.01)
                continue
            worst = max(worst, abs(hi - lo))
            f = np.array([1e3, 3e3, 9e3, 10e3, 20e3, 40e3, 50e3])
            lv = nz.ma_rain_spectrum_db(f, r, u)
            assert np.all((lv > 38.0) & (lv < 80.0)), (u, r, lv)
    assert worst < 2.5, worst


def test_monotonic_in_rain_rate_where_the_paper_says_so():
    """1-10 kHz: "the spectrum level increases with rainfall rate" (Sec. IV, p. 3558) and eqs. (6)-(8) rise with R at every
    f in 1-10 kHz (continuous R). 10-20 kHz, rain above 10 mm/h: "proportional to the rainfall rate" (Sec. V.D): the bins
    rise at 15.5 kHz in every wind row but 6-8 m/s (the suspect cell)."""
    f = np.linspace(1.0, 9.99, 40)
    rates = np.geomspace(2.0, 200.0, 60)
    lv = np.array([nz.ma_rain_1_10khz_db(f, r) for r in rates])
    assert np.all(np.diff(lv, axis=0) > 0.0)
    for u in (1.0, 3.0, 5.0, 9.0, 11.0):
        seq = [float(nz.ma_rain_10_50khz_db(15.5, r, u)) for r in (15.0, 25.0, 40.0, 60.0, 85.0, 150.0)]
        assert np.all(np.diff(seq) > 0.0), (u, seq)


def test_ranges_are_refused_and_the_band_is_said():
    with pytest.raises(ValueError, match="rain rate"):
        nz.ma_rain_spectrum_db([5e3], 1.0, 5.0)                       # below 2 mm/h: "not modeled" (Sec. VII)
    with pytest.raises(ValueError, match="rain rate"):
        nz.ma_rain_spectrum_db([5e3], 250.0, 5.0)
    with pytest.raises(ValueError, match="wind speed"):
        nz.ma_rain_spectrum_db([5e3], 20.0, 13.0)
    with pytest.raises(ValueError, match="2-5 mm/h at 10-12"):
        nz.ma_rain_spectrum_db([20e3], 3.0, 11.0)
    with pytest.warns(nz.RainNoiseBandWarning, match="1 to 50 kHz"):
        out = nz.ma_rain_spectrum_db([500.0, 5e3, 120e3], 20.0, 5.0)
    assert out[0] == -np.inf and out[2] == -np.inf and np.isfinite(out[1])
    with pytest.raises(ValueError, match="rain rate"):
        _noise_spectrum({"wind_speed": 5.0, "shipping": 0.5, "rain_rate_mm_hr": 1.0})
    with pytest.raises(ValueError, match="fitted"):
        _noise_spectrum({"model": "fitted", "file": "x", "rain_rate_mm_hr": 20.0})


def test_no_rain_is_the_present_model_to_the_bit(tmp_path):
    """Key absent, 0 or null: the spectrum function is the Wenz one, value for value, and a scenario's record is bit-identical."""
    f = np.geomspace(10.0, 500e3, 300)
    base = _noise_spectrum({"wind_speed": 5.0, "shipping": 0.5})
    for extra in ({}, {"rain_rate_mm_hr": 0}, {"rain_rate_mm_hr": 0.0}, {"rain_rate_mm_hr": None}):
        assert np.array_equal(_noise_spectrum({"wind_speed": 5.0, "shipping": 0.5, **extra})(f), base(f))
    with_rain = _noise_spectrum({"wind_speed": 5.0, "shipping": 0.5, "rain_rate_mm_hr": 25.0})
    assert np.array_equal(with_rain(np.array([120e3, 300e3])), base(np.array([120e3, 300e3])))      # nothing above 50 kHz
    a = run_scenario("configs/scenarios/flank_rain_25mmh.yaml", overrides={"receiver": {"ambient_noise": {"rain_rate_mm_hr": 0.0}}})
    from gpusonar.config import load_scenario_config
    plain = load_scenario_config("configs/scenarios/flank_rain_25mmh.yaml", expand=False)
    # the scene as the tree wrote it before the key: `ambient_noise: true` (the Wenz fit at the environment's wind and
    # shipping). An EMPTY mapping would switch the noise off altogether (`_noise_spectrum` returns None for it).
    plain["receiver"]["ambient_noise"] = True
    import yaml
    path = tmp_path / "flank_no_rain.yaml"
    path.write_text(yaml.safe_dump(plain), encoding="utf-8")
    b = run_scenario(str(path))
    assert np.array_equal(a.records[0].samples.array, b.records[0].samples.array)


def test_power_sum_with_the_wind_term():
    """Eq. (11): 10 log10(10^(wind/10) + 10^(rain/10)), with the tree's Wenz fit as the wind term."""
    f = np.array([1.5e3, 5e3, 8e3, 12e3, 30e3])
    got = _noise_spectrum({"wind_speed": 7.0, "shipping": 0.3, "rain_rate_mm_hr": 40.0})(f)
    want = 10.0 * np.log10(10.0 ** (nz.wenz_spectrum_db(f, 7.0, 0.3) / 10.0) + 10.0 ** (nz.ma_rain_spectrum_db(f, 40.0, 7.0) / 10.0))
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


@pytest.mark.parametrize("engine", ["numpy", "cpp"])
def test_a_records_noise_spectrum_is_the_models(engine):
    """End to end: flank_rain_25mmh with its target removed, one ping, both engines: the record's noise spectrum level
    (|FFT|^2 / (2 fs N) per channel, the complex envelope's convention of sim/noise.py, averaged over 32 channels and
    bands of 200 bins, minus sensitivity and gain) against the scenario's model spectrum (Wenz 5 m/s + rain 25 mm/h) at
    the band centres from 1.6 to 8.4 kHz. Tolerance 0.4 dB: the estimator's spread is 10 log10(1 + 1 / sqrt(K)) with
    K = 32 x 200 = 6400 bins, 0.05 dB, but neighbouring hydrophones are not independent at all frequencies (isotropic
    coherence) and the spectrum varies across a band (ours; measured worst in the report)."""
    from gpusonar.config import load_scenario_config
    from gpusonar.sim import engine as sim_engine
    if engine == "cpp" and not sim_engine.HAVE_CPP:
        pytest.skip("C++ simulator not built")
    over = {"scene": [], "sonar_overrides": {"receive": {"window": {"range": [900.0, 2400.0]}}}}
    res = run_scenario("configs/scenarios/flank_rain_25mmh.yaml", overrides=over, engine=engine)
    rec = res.records[0]
    x = np.asarray(rec.samples.array, dtype=complex)
    fs, n, fc = rec.samples.sample_rate, x.shape[1], rec.samples.center_frequency
    cfg = load_scenario_config("configs/scenarios/flank_rain_25mmh.yaml", over)
    sens = float(cfg.get("sonar_overrides", {}).get("receive", {}).get("sensitivity_db") or 0.0)
    from gpusonar.sonar import SonarModel
    sm = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))
    sens = float(sm.config["receive"].get("sensitivity_db") or 0.0) + float(sm.config["receive"].get("gain_db", 0.0))
    p = np.mean(np.abs(np.fft.fft(x, axis=1)) ** 2, axis=0) / (2.0 * fs * n)
    f = fc + np.fft.fftfreq(n, 1.0 / fs)
    order = np.argsort(f)
    f, p = f[order], p[order]
    model = _noise_spectrum(cfg["receiver"]["ambient_noise"])
    worst = 0.0
    for centre in np.arange(1.6e3, 8.5e3, 0.6e3):
        sel = np.argsort(np.abs(f - centre))[:200]
        got = 10.0 * math.log10(np.mean(p[sel])) - sens
        want = 10.0 * math.log10(np.mean(10.0 ** (model(f[sel]) / 10.0)))
        worst = max(worst, abs(got - want))
        assert got == pytest.approx(want, abs=0.4), (centre, got, want)
    print(f"worst |measured - model| = {worst:.3f} dB")


def test_drizzle_peak_where_the_paper_puts_it():
    """"Light rain (< 10 mm/h) has a unique signal from 13 to 25 kHz" (Sec. IV, p. 3558; Table I: small drops 13-25 kHz):
    the 10-50 kHz maximum of the 2-5 mm/h spectrum lies there in every wind row (measured 15.0-15.8 kHz), of the 5-10 mm/h
    one below 6 m/s (13.4-14.2 kHz); above 6 m/s the wind suppresses it (Sec. IV.A), so it is not asserted there."""
    f = np.linspace(10e3, 50e3, 4001)
    for r, winds in ((3.0, (1.0, 3.0, 5.0, 7.0, 9.0)), (7.0, (1.0, 3.0, 5.0))):
        for u in winds:
            peak = f[np.argmax(nz.ma_rain_spectrum_db(f, r, u))]
            assert 13e3 <= peak <= 25e3, (r, u, peak)
