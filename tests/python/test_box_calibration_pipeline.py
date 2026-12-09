"""tools/run_box_calibration.py end to end on a simulated log with hidden truth (CAL-3, sonar-4g8b), the K-clutter
estimator on synthetic compound-K frames, and the git-safe exporter on input that holds raw samples, file paths and
latitude / longitude. No real data: the "real" log is the simulator's, so model error is not in these numbers."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
from scipy.stats import gamma as gamma_dist

import gpusonar as gs
from gpusonar import k_clutter_fit, simcal
from gpusonar.config import _Loader, load_scenario_config
from gpusonar.sim import run_scenario

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import run_box_calibration as rbc  # noqa: E402

HOST = gs.core.Backend.Host
TRUE_BOTTOM_DB, TRUE_NOISE_DB, TRUE_K, TRUE_CORR_M = 4.5, 42.0, 2.5, 10.0


# --- the estimator on frames whose statistics are known exactly ----------------------------------------------------

def k_frames(nu, corr_m, *, pings=6, rows=600, cols=400, step_m=0.5, trend_db=20.0, seed=1):
    """Unit-mean Gamma(nu) texture with a Gaussian-copula correlation of e^-1 length `corr_m`, times exponential speckle
    (independent per cell), times a falling range trend that the estimator must remove."""
    rng = np.random.default_rng(seed)
    sigma = corr_m / step_m / 2.0                   # smoothed white noise: correlation exp(-l^2 / (4 sigma^2)), e^-1 at 2 sigma
    out = []
    g = gaussian_filter(rng.standard_normal((rows, cols)), sigma, mode="wrap")
    g /= g.std()
    tau = gamma_dist.ppf(np.clip(ndtr(g), 1e-12, 1 - 1e-12), nu, scale=1.0 / nu)
    trend = 10 ** (-trend_db * np.linspace(0.0, 1.0, rows) / 10.0)[:, None]
    for _ in range(pings):
        out.append(trend * tau * rng.exponential(1.0, (rows, cols)))
    return np.asarray(out), np.arange(rows) * step_m + 50.0, np.arange(cols) * step_m / 100.0


@pytest.mark.parametrize("nu", [0.8, 1.0, 2.5, 6.0])     # 0.8: the spikiest printed by Lyons and Abraham 1999 Table VI (0.769)
def test_k_shape_from_known_compound_k_frames(nu):
    frames, r, b = k_frames(nu, 10.0)
    fit = k_clutter_fit.fit_k_clutter_texture(frames, r, b, speckle_range_m=0.5, speckle_bearing_rad=0.005, bootstrap=50)
    print(fit.summary())
    assert fit.k_shape == pytest.approx(nu, rel=0.15)
    assert fit.k_shape_moment == pytest.approx(nu, rel=0.3)
    assert fit.ks_k < fit.ks_rayleigh and fit.ks_k < 0.02
    assert fit.k_shape_ci95[0] <= nu * 1.1 and fit.k_shape_ci95[1] >= nu * 0.9
    assert fit.texture_corr_m == pytest.approx(10.0, rel=0.35)


@pytest.mark.parametrize("profile", ["0.8", "ramp"])
def test_a_rayleigh_share_in_the_band_is_undone_by_the_row_shares(profile):
    """sonar-s9mc: K texture of shape 2.5 mixed in amplitude with a Rayleigh component at a known share s per row
    (I = (s tau + 1 - s) E). Uncorrected, the fit reads the mixture as a less spiky bed: about nu / s^2 by the moment
    and more by the log statistic (measured: 4.78 and 4.10 at s 0.8; 3.59 and 3.28 on a 0.99-0.79 ramp, against
    nu / mean(s^2) 3.91 and 3.14). With row_share the fit returns the bed's shape (2.62-2.65 measured, the estimator's
    own +0.1 at s = 1 included), keeps the uncorrected value, and its block-bootstrap interval covers the truth."""
    nu, rows = 2.5, 600
    share = np.full(rows, 0.8) if profile == "0.8" else np.linspace(0.99, 0.79, rows)
    _, r, b = k_frames(nu, 10.0, pings=1)
    rng = np.random.default_rng(11)
    z = gaussian_filter(rng.standard_normal((rows, 400)), 10.0 / 0.5 / 2.0, mode="wrap")
    z /= z.std()
    tex = gamma_dist.ppf(np.clip(ndtr(z), 1e-12, 1 - 1e-12), nu, scale=1.0 / nu)
    mixed = np.asarray([(share[:, None] * tex + 1.0 - share[:, None]) * rng.exponential(1.0, (rows, 400)) for _ in range(6)])
    raw = k_clutter_fit.fit_k_clutter_texture(mixed, r, b, bootstrap=0)
    fit = k_clutter_fit.fit_k_clutter_texture(mixed, r, b, bootstrap=60, row_share=share)
    assert raw.k_shape > 1.25 * nu                                     # the bias the correction removes
    assert fit.k_shape_uncorrected == pytest.approx(raw.k_shape, rel=1e-12)
    assert fit.k_shape == pytest.approx(nu, rel=0.12)
    assert fit.k_shape_moment == pytest.approx(nu, rel=0.15)
    assert fit.mean_share_squared == pytest.approx(np.mean(share ** 2), rel=1e-12)
    assert fit.k_shape_ci95[0] <= nu <= fit.k_shape_ci95[1]
    assert fit.texture_corr_m == pytest.approx(10.0, rel=0.35)
    one = k_clutter_fit.fit_k_clutter_texture(mixed, r, b, bootstrap=0, row_share=np.ones(rows))
    assert one.k_shape == pytest.approx(raw.k_shape, rel=1e-6)          # s = 1 everywhere: no correction


def test_rayleigh_frames_give_no_k_shape():
    rng = np.random.default_rng(4)
    frames = rng.exponential(1.0, (4, 400, 300)) * np.linspace(1.0, 0.1, 400)[None, :, None]
    fit = k_clutter_fit.fit_k_clutter_texture(frames, np.arange(400) * 0.5, np.arange(300) * 0.01, bootstrap=0)
    assert fit.k_shape is None and fit.overrides()["k_shape"] is None


def test_k_exceedance_is_a_distribution():
    for nu in (0.5, 2.5, 10.0):
        x = np.linspace(0.0, 40.0, 40001)
        p = k_clutter_fit.k_exceedance(x, nu)
        assert p[0] == pytest.approx(1.0, abs=1e-6) and np.all(np.diff(p) <= 1e-12)
        assert np.trapezoid(p, x) == pytest.approx(1.0, abs=2e-3)            # unit mean: integral of P(I > x)


def test_k_median_ratio_against_draws_and_its_limits():
    """sonar-s9mc: the median of unit-mean K intensity over ln 2 (the Rayleigh median), from the exact exceedance
    (ours); checked against 400 000 compound draws. 1 for Rayleigh (None, huge nu); falls as the tail gets heavier."""
    rng = np.random.default_rng(7)
    for nu in (1.0, 2.5, 6.0):
        draws = rng.gamma(nu, 1.0 / nu, 400_000) * rng.exponential(1.0, 400_000)
        assert k_clutter_fit.k_median_ratio(nu) == pytest.approx(np.median(draws) / np.log(2.0), rel=6e-3)
    assert 10 * np.log10(k_clutter_fit.k_median_ratio(2.5)) == pytest.approx(-1.060, abs=1e-3)
    assert k_clutter_fit.k_median_ratio(None) == 1.0 and k_clutter_fit.k_median_ratio(1e5) == 1.0
    r = [k_clutter_fit.k_median_ratio(nu) for nu in (0.5, 1.0, 2.5, 30.0, 99.0, 101.0, 1000.0)]
    assert np.all(np.diff(r) > 0) and r[-1] < 1.0
    # the Bessel form (nu <= 100) and the integral form (nu > 100) meet
    assert k_clutter_fit.k_median_ratio(100.0) == pytest.approx(k_clutter_fit.k_median_ratio(100.0 + 1e-9), abs=1e-8)


def _synthetic_fls(levels="absolute"):
    """A calibrate_fls problem with given bases (no simulation): two boundary items and noise, observed with known
    coefficients; the scenario is the end-to-end test's starting one."""
    r = np.linspace(26.0, 290.0, 120)
    bases = {"boundary:0": 1e-3 * np.exp(-r / 40.0) * (1 + 0.3 * np.sin(r / 7.0)) ** 2,
             "boundary:1": 4e-4 * np.exp(-((r - 60.0) / 25.0) ** 2) + 1e-7,
             "noise": np.full(r.size, 2e-6)}
    profile = 2.8 * bases["boundary:0"] + 0.7 * bases["boundary:1"] + 1.3 * bases["noise"]
    obs = simcal.FlsObservation(r, profile, np.radians(np.arange(-40.0, 40.1, 1.0)), levels, 3)
    return obs, start_cfg(), bases


def test_calibrate_fls_without_k_shapes_is_unchanged_bit_for_bit():
    """sonar-s9mc: the K median correction is opt-in. k_shapes None, all None, or naming a boundary as None gives
    the same calibration as before, bit for bit (every field, overrides included), on Rayleigh bases."""
    obs, cfg, bases = _synthetic_fls()
    ref = simcal.calibrate_fls(obs, cfg, bases=bases)
    for ks in ({0: None}, [None, None], {}):
        cal = simcal.calibrate_fls(obs, cfg, bases=bases, k_shapes=ks)
        assert cal.boundaries == ref.boundaries and cal.overrides() == ref.overrides()
        assert cal.noise_offset_db == ref.noise_offset_db and cal.fit_rms_db == ref.fit_rms_db
        assert np.array_equal(cal.fitted_db, ref.fitted_db)
        assert all(np.array_equal(cal.parts_db[k], ref.parts_db[k]) for k in ref.parts_db)
    assert "k_shape" not in ref.overrides()["reverberation"][0]
    assert all(np.array_equal(ref.bases[k], bases[k]) for k in bases)


@pytest.mark.parametrize("levels", ["absolute", "relative"])
def test_calibrate_fls_k_shape_moves_only_that_boundary_by_the_median_correction(levels):
    """sonar-s9mc: with k_shapes={0: 2.5} the first boundary's offset rises by -10 log10 k_median_ratio(2.5)
    = +1.060 dB; the fitted profile, the other boundary and the noise stay (relative levels: noise held); the
    overrides carry k_shape with the corrected offset."""
    obs, cfg, bases = _synthetic_fls(levels)
    ref = simcal.calibrate_fls(obs, cfg, bases=bases)
    cal = simcal.calibrate_fls(obs, cfg, bases=bases, k_shapes={0: 2.5})
    corr = -10 * np.log10(k_clutter_fit.k_median_ratio(2.5))
    assert cal.boundaries[0]["offset_db"] - ref.boundaries[0]["offset_db"] == pytest.approx(corr, abs=1e-9)
    assert cal.boundaries[0]["k_median_correction_db"] == pytest.approx(corr, abs=1e-12)
    assert cal.boundaries[1]["offset_db"] == pytest.approx(ref.boundaries[1]["offset_db"], abs=1e-9)
    assert cal.noise_offset_db == pytest.approx(ref.noise_offset_db, abs=1e-9)
    assert np.allclose(cal.fitted_db, ref.fitted_db, atol=1e-9) and cal.fit_rms_db == pytest.approx(ref.fit_rms_db, abs=1e-12)
    assert cal.boundaries[0]["share"] == pytest.approx(ref.boundaries[0]["share"], rel=1e-9)
    over = cal.overrides()["reverberation"]
    assert over[0]["k_shape"] == 2.5 and "k_shape" not in over[1]
    if levels == "absolute":
        assert ref.boundaries[0]["offset_db"] == pytest.approx(10 * np.log10(2.8), abs=1e-6)
    item_k = dict(cfg["reverberation"][0], k_shape=3.0)         # a basis simulated with texture is not scaled again
    cfg_k = dict(cfg, reverberation=[item_k] + cfg["reverberation"][1:])
    assert simcal.calibrate_fls(obs, cfg_k, bases=bases, k_shapes={0: 2.5}).boundaries[0]["offset_db"] == \
        ref.boundaries[0]["offset_db"]
    with pytest.raises(ValueError):
        simcal.calibrate_fls(obs, cfg, bases=bases, k_shapes={5: 2.5})
    with pytest.raises(ValueError):
        simcal.calibrate_fls(obs, cfg, bases={"noise": bases["noise"]})


# --- the exporter --------------------------------------------------------------------------------------------------

LEAKY = {
    "fit_rms_db": 0.31, "noise_level_db": 42.1, "levels_mode": "relative", "k_shape": 2.4, "pings": 6, "mode": "fls",
    "boundaries": [{"index": 0, "offset_db": 4.4, "share": 0.9, "constrained": True, "model": "lambert",
                    "item": {"boundary_z": 45.0}}],
    "samples": [0.001 * k for k in range(4096)],
    "records_path": "/data/field_trials/run_01/capture.wav",
    "sidecar": "capture.yaml",
    "frame_origin_lla": [-31.9512, 115.8612, 0.0],
    "lat": -31.9512, "lon": 115.8612,
    "site": "-31.95120, 115.86120",
    "recording_start_ns": 1700000000000000000,
}


def test_the_checker_names_samples_paths_and_coordinates():
    with pytest.raises(rbc.ExportViolation) as err:
        rbc.assert_export_safe(LEAKY)
    msg = str(err.value)
    for what in ("raw samples: samples", "file path: records_path", "file path: sidecar", "coordinates: frame_origin_lla",
                 "coordinates: lat", "coordinates: lon", "coordinates: site", "time stamp: recording_start_ns"):
        assert what in msg, what


def test_export_holds_no_samples_paths_or_coordinates(tmp_path):
    over = {"reverberation": [{"boundary_z": 45.0, "offset_db": 4.4, "k_shape": 2.4, "correlation_length_m": 9.5,
                               "file": "/data/x.wav", "samples": list(range(100))}],
            "receiver": {"ambient_noise": {"level_db": 42.1, "file": "/data/noise_model.h5"}},
            "frame_origin_lla": [-31.95, 115.86, 0.0]}
    js, ym = rbc.export_safe(tmp_path / "export", "run01", LEAKY, over)
    assert sorted(p.name for p in (tmp_path / "export").iterdir()) == ["run01_overrides.yaml", "run01_summary.json"]
    for path in (js, ym):
        text = path.read_text()
        data = json.loads(text) if path.suffix == ".json" else yaml.load(text, Loader=_Loader)
        rbc.assert_export_safe(data)                                     # the same checks, on what was written
        assert "/" not in text and ".wav" not in text and ".h5" not in text and ".yaml" not in text    # no path at all
        assert "31.95" not in text and "115.86" not in text and '"lat' not in text and '"lon' not in text and "lla" not in text
        assert "0.001" not in text and "4095" not in text and "17000000" not in text           # no samples, no time stamp
    summary = json.loads(js.read_text())
    assert summary["k_shape"] == 2.4 and summary["boundaries"] == [{"index": 0, "offset_db": 4.4, "share": 0.9, "constrained": True,
                                                                    "model": "lambert"}]
    assert set(summary) <= set(rbc.EXPORT_SUMMARY_KEYS)
    assert yaml.load(ym.read_text(), Loader=_Loader) == {"reverberation": [{"offset_db": 4.4, "k_shape": 2.4, "correlation_length_m": 9.5}],
                                                          "receiver": {"ambient_noise": {"level_db": 42.1}}}
    with pytest.raises(rbc.ExportViolation):
        rbc.export_safe(tmp_path / "bad", "../escape", LEAKY, over)


def test_detrend_takes_frames_shorter_than_its_window():
    """Project audit 2026-12: detrend with fewer rows than 2 * detrend_rows + 1 raised a broadcast ValueError
    (np.convolve mode="same" returns the longer length); it now divides by the mean over the rows there are, and on
    long frames the result is unchanged."""
    rng = np.random.default_rng(3)
    short = rng.exponential(1.0, (2, 10, 7))
    u = k_clutter_fit.detrend(short, detrend_rows=25)
    assert u.shape == short.shape
    assert np.allclose(u, short / short.mean())
    long_frames = rng.exponential(1.0, (2, 200, 7))
    u = k_clutter_fit.detrend(long_frames, detrend_rows=3)
    row = long_frames.sum(axis=(0, 2))
    assert u[0, 100, 0] == pytest.approx(long_frames[0, 100, 0] / (row[97:104].sum() / (7 * 2 * 7)), rel=1e-12)


def test_texture_rows_take_the_longest_run_where_the_first_boundary_dominates():
    """Project audit 2026-12 (sonar-4g8b follow-up): the first boundary's model share of the hidden-K box run, measured
    (bins 26.1 to 54.9 m; 0.95 in the first bin, then the surface carries 55 to 99.6 % from 28 to 40 m). Before, the
    span from the first to the last bin at >= 0.8 was fitted (26 to 55 m), so the Rayleigh surface dominated most of
    the rows the K shape came from (k_shape 11.5 for a truth of 2.5)."""
    bins = np.array([26.1, 28.3, 30.5, 32.7, 35.0, 37.2, 39.4, 41.6, 43.8, 46.1, 48.3, 50.5, 52.7, 54.9, 57.2, 59.4])
    share = np.array([0.948, 0.449, 0.014, 0.004, 0.055, 0.218, 0.456, 0.738, 0.877, 0.94, 0.994, 0.996, 0.98, 0.839,
                      0.241, 0.03])
    fine = np.arange(25.0, 60.0, 0.06)
    rows = rbc.texture_rows(fine, bins, share, 0.8)
    assert fine[rows].min() == pytest.approx(42.7, abs=0.07) and fine[rows].max() == pytest.approx(56.05, abs=0.07)
    assert not rows[(fine > 27.2) & (fine < 42.6)].any()
    assert not rbc.texture_rows(fine, bins, share, 0.9999).any()


# --- end to end ----------------------------------------------------------------------------------------------------

def start_cfg(surface=True):
    cfg = load_scenario_config("fls_120k_transit", {"environment": {"water_depth_m": 45.0}})
    cfg["fidelity"] = "free_field"
    cfg.pop("propagation")
    if not surface:                                   # the seabed alone: no Rayleigh surface item over the K bed
        cfg["reverberation"] = cfg["reverberation"][:1]
    cfg["receiver"].pop("self_noise", None)      # the scene's receiver self-noise (sonar-lhd7) is not a term the box fits
    return cfg


def _box_run(tmp, *, k_texture, chain=True, surface=True, pings=6, interval_s=None, seed=99):
    cfg = start_cfg(surface)
    cfg["reverberation"][0].update(offset_db=TRUE_BOTTOM_DB)
    if k_texture:
        cfg["reverberation"][0].update(k_shape=TRUE_K, correlation_length_m=TRUE_CORR_M)
    cfg["receiver"]["ambient_noise"] = {"level_db": TRUE_NOISE_DB}
    cfg["pings"]["count"] = pings
    if interval_s is not None:
        cfg["pings"]["interval"] = interval_s
    cfg["scene"] = []
    cfg["seed"] = seed
    from gpusonar import trial_ingest
    trial_ingest.write_records(tmp / "log.h5", run_scenario(cfg, backend=HOST).records)
    (tmp / "start.yaml").write_text(simcal.format_overrides_yaml(start_cfg(surface)))
    args = [sys.executable, str(ROOT / "tools" / "run_box_calibration.py"), "--records", tmp / "log.h5",
            "--scenario-config", tmp / "start.yaml", "--mode", "fls", "--levels", "absolute", "--backend", "host",
            "--work-dir", tmp / "work", "--export-safe", tmp / "work" / "git_safe_export", "--trial-slug", "synthetic01"]
    if chain:
        chain_cfg = {"bearings_deg": [-40.0, 40.0, 1.0], "range_cell_m": 1.0,
                     "cfar": {"pfa": 1.0e-6, "guard_m": 15.0, "train_m": 50.0}, "min_snr_db": 12.0, "backend": "host",
                     "tracker": {"range_sigma": 3.0, "bearing_sigma_deg": 1.0, "confirm_hits": 3, "max_misses": 2},
                     "classify": {"min_speed": 1.0, "static_speed": 0.6, "max_fit_rms": 10.0, "multipath": None}}
        (tmp / "chain.yaml").write_text(yaml.safe_dump(chain_cfg))
        args += ["--chain", tmp / "chain.yaml", "--target-free"]
    p = subprocess.run(args, capture_output=True, text=True, timeout=3000, env=dict(os.environ, OMP_NUM_THREADS="1"), cwd=tmp)
    print(p.stdout[-4000:])
    assert p.returncode == 0, p.stderr[-4000:]
    return tmp, json.loads((tmp / "work" / "git_safe_export" / "synthetic01_summary.json").read_text())


@pytest.fixture(scope="module")
def box_run(tmp_path_factory):
    """A Rayleigh seabed 4.5 dB stronger and noise at 42 dB, hidden from the calibration."""
    return _box_run(tmp_path_factory.mktemp("box"), k_texture=False)


def test_hidden_strengths_and_noise_come_back(box_run):
    _tmp, s = box_run
    bottom = s["boundaries"][0]
    assert bottom["constrained"] and bottom["offset_db"] == pytest.approx(TRUE_BOTTOM_DB, abs=0.6)
    assert s["noise_constrained"] and s["noise_level_db"] == pytest.approx(TRUE_NOISE_DB, abs=0.6)
    assert s["fit_rms_db"] < 0.5
    assert s["levels_mode"] == "absolute"
    assert s["k_shape"] is None                       # a Rayleigh seabed is reported as Rayleigh (k_shape: null)
    assert "k_median_correction_db" not in bottom     # no K shape: no median correction (sonar-s9mc)


@pytest.mark.parametrize("seed", [99, 1, 2, 3, 4])
def test_hidden_k_texture_comes_back(tmp_path_factory, seed):
    """A K-distributed seabed (k_shape 2.5, correlation 10 m, +4.5 dB) and noise at 42 dB, hidden from the calibration;
    acceptance (CAL-3): offset within 0.6 dB, noise within 0.6 dB, k_shape in [1.8, 3.5], fit RMS below 0.5 dB.

    Was a strict xfail (sonar-4g8b, project audit 2026-12 item K) for three causes; sonar-s9mc removed the last two:
    1. the texture band (fixed in the audit: the longest run where the bottom dominates);
    2. the scene: in fls_120k_transit the Rayleigh surface item carries 55-99.6 % of the power at 28-41 m and is 4-8 dB
       above the bottom almost everywhere, so the K shape came from surface-dominated rows (7.1 to 11.5). Here the
       seabed is the only boundary item (texture band 72-200 m, 13 correlation lengths);
    3. the estimator: calibrate_fls fits a median over bearings with Rayleigh bases, and the median of K intensity at
       nu 2.5 is 1.06 dB below Rayleigh's at the same mean (k_clutter_fit.k_median_ratio, ours); the runner now refits
       with the fitted shape (calibrate_fls k_shapes). Measured: k_shape 2.96 (CI 2.62-3.47), correction +0.91 dB,
       bottom +3.68 -> +4.59 dB, noise 42.08 dB, correlation 9.7 m, texture band 72-200 m.
    4. the shape (sonar-s9mc follow-on): the band reaches rows where the bottom carries only 80 % of the power, and
       the Rayleigh noise added there reads as a less spiky bed (shape about nu / s^2). Uncorrected, seeds 99, 1, 2,
       3, 4 gave 2.96, 3.20, 3.03, 2.87, 2.73 (mean 2.96); with each row's share (k_clutter_fit row_share) 2.53,
       2.73, 2.58, 2.43, 2.30 (mean 2.51); restricting the band to share >= 0.95 instead only gets to a mean of 2.73.
       The interval is a block bootstrap over tiles 4 correlation lengths wide, all pings together (the pings share
       the texture); with 1-length tiles it missed 2.5 at seeds 1 and 4 (2.61-2.85, 2.20-2.43; measured).
    Also: a world-fixed K texture with 10 m correlation seen from 6 pings 1 m apart leaves +-2 to 4 dB ripple in the
    median profile at 30-110 m (fit RMS 1.15 dB with the surface removed, measured): the pings here are 6 s apart
    (12 m of track each, 10 pings) so each range sees about ten texture patches (fit RMS 0.32 dB, measured)."""
    _tmp, s = _box_run(tmp_path_factory.mktemp("boxk"), k_texture=True, chain=False, surface=False, pings=10,
                       interval_s=6.0, seed=seed)
    assert s["k_shape_uncorrected"] is not None and s["k_shape_uncorrected"] > s["k_shape"]    # the band's noise share
    assert s["k_shape_ci95"][0] <= TRUE_K <= s["k_shape_ci95"][1]
    assert s["boundaries"][0]["k_median_correction_db"] == pytest.approx(
        -10.0 * np.log10(k_clutter_fit.k_median_ratio(s["k_shape"])), abs=1e-9)
    assert s["boundaries"][0]["offset_db"] == pytest.approx(TRUE_BOTTOM_DB, abs=0.6)
    assert s["noise_level_db"] == pytest.approx(TRUE_NOISE_DB, abs=0.6)
    assert s["k_shape"] is not None and 1.8 <= s["k_shape"] <= 3.5
    assert abs(s["k_shape"] - TRUE_K) <= 0.5                    # tightened (sonar-s9mc): measured 2.30-2.73
    assert s["fit_rms_db"] < 0.5


def test_both_live_chain_engines_agree_and_the_export_is_clean(box_run):
    tmp, s = box_run
    assert s["engines_agree"] is True and s["false_alarms_per_ping"] is not None
    export = tmp / "work" / "git_safe_export"
    assert sorted(p.name for p in export.iterdir()) == ["synthetic01_overrides.yaml", "synthetic01_summary.json"]
    for p in export.iterdir():
        text = p.read_text()
        assert str(tmp) not in text and "/" not in text and ".h5" not in text and '"lat' not in text and "lla" not in text
    over = yaml.load((export / "synthetic01_overrides.yaml").read_text(), Loader=_Loader)
    assert over["reverberation"][0]["offset_db"] == pytest.approx(s["boundaries"][0]["offset_db"], abs=1e-3)
    assert over["receiver"]["ambient_noise"]["level_db"] == pytest.approx(s["noise_level_db"], abs=0.01)
    work = sorted(p.name for p in (tmp / "work").iterdir())
    assert {"calibration_summary.json", "calibration_overrides.yaml", "calibration.log"} <= set(work)
