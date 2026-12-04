"""cfar.noise_model map (opt-in, sonar-cl0q): the detector's null on noise that is not white across the band.

The deployed chain ran seven to eight times over its false-alarm budget at the deep 12 km site (D-328). Two causes, found by
controlled replay (docs/tasks/AUDIT_MEASUREMENTS.md, "The false alarms at the deep site"; docs/PHYSICS_NOTES.md Sec. 47):
the cell mean's looks are taken from the replica's autocorrelation, which is that of WHITE noise after compression, while the
noise the beams hold is not white across the band (the ambient spectrum's slope, the array's rejection of isotropic noise
varying with frequency), so a cell mean holds fewer looks and its tail is heavier; and the hull scale's top-K model draws
its highlights from the sub-blocks' variance-equivalent looks, fewer than the samples whose maximum each sub-block takes.

Here, on synthetic compressed noise with the replica's own correlation (white) and with that spectrum tilted across the band:
the arithmetic of the plan (thresholds against the true tail), which fails with the replica's numbers and holds with the map's.
"""

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import buildspec as bs, detect, live
from gpusonar.config import load_scenario_config
from gpusonar.sonar import SonarModel

core = gs.core
ROWS, K, STEP = 3, 8, 0.25
CFG = {"bearings_deg": [-60.0, 60.0, 0.5], "cfar": {"hull_span_m": 100.0, "hull_highlights": 5}}


@pytest.fixture(scope="module")
def template():
    """The deployed baseline build's sonar at the deep scene's window (an empty record: band, pulse, array)."""
    sonar = bs.names(bs.load("popoto_face_3x32"))["sonar"]
    overrides = load_scenario_config("popoto_12km_deep_sea_state_5", expand=False)["sonar_overrides"]
    return SonarModel.load(sonar, overrides).make_record(gs.core.Pose(), environment={"sound_speed": 1500.0})


def _noise(template, tilt: float, n_lines: int, n_samples: int, seed: int) -> np.ndarray:
    """Power of ROWS rows added, mean 1, [n_lines, n_samples] map samples STEP m apart: complex Gaussian noise whose
    spectrum on the map's sampling is the replica's (the transform of its autocorrelation) times exp(tilt x frequency),
    frequency in cycles a sample. tilt 0: white noise after compression."""
    r = np.asarray(core.live_sample_correlation(template, STEP, 64))
    c = np.zeros(n_samples)
    c[:len(r)] = r
    c[-len(r) + 1:] = r[1:][::-1]
    spectrum = np.maximum(np.fft.fft(c).real, 0.0) * np.exp(tilt * np.fft.fftfreq(n_samples))
    spectrum *= n_samples / spectrum.sum()
    rng = np.random.default_rng(seed)
    out = np.zeros((n_lines, n_samples))
    for _ in range(ROWS):
        w = (rng.standard_normal((n_lines, n_samples)) + 1j * rng.standard_normal((n_lines, n_samples))) / np.sqrt(2.0)
        out += np.abs(np.fft.ifft(w * np.sqrt(spectrum), axis=1) * np.sqrt(n_samples)) ** 2
    return out / ROWS


def _plans(template, noise_looks):
    replica = live.detector_plan(template, CFG, rows=ROWS)
    mapped = live.detector_plan(template, dict(CFG, cfar=dict(CFG["cfar"], noise_model="map")), rows=ROWS, noise_looks=noise_looks)
    return replica, mapped


def test_the_measured_looks_are_the_same_in_both_engines_and_right_on_independent_cells():
    """map_cell_looks: the C++ function and the NumPy one give the same number; on cells that are independent Gamma(a)
    the number is a per row; echoes (above the clip) and the cells whose background they raise are left out (with them in,
    the looks read far fewer); a map too short for a whole window gives NaN."""
    rng = np.random.default_rng(7)
    a = 13.5
    m = (rng.gamma(a, 1.0 / a, size=(40, 900)) * 3e-6).astype(np.float32)
    m[5, 400] = 1.0                                   # an echo, 50 dB over the noise: its neighbours' background is left out
    m[9, 300:303] = 3e-5                              # an extended one, 10 dB
    py = detect.map_cell_looks(m, 50, 150, rows=3)
    cpp = core.live_map_cell_looks(m, 50, 150, 3)
    assert cpp == pytest.approx(py, rel=1e-9)
    assert 3.0 * py == pytest.approx(a, rel=0.03)
    assert np.isnan(detect.map_cell_looks(m[:, :300], 50, 150, rows=3)) and np.isnan(core.live_map_cell_looks(m[:, :300], 50, 150, 3))
    assert detect.rounded_looks(4.567) == pytest.approx(4.57) and detect.rounded_looks(4.564) == pytest.approx(4.56)


def test_the_plan_takes_the_measured_looks_and_never_relaxes(template):
    """With noise_looks below the replica's a cell mean holds that many looks in the plan (its weights' variance-equivalent
    number) and its threshold rises; at or above the replica's the cell statistics are the replica's; the hull counts
    every sample of its window as a draw (blocks x block cells x samples per cell) and its threshold rises."""
    replica, mapped = _plans(template, 4.6)
    assert replica["scales"][1]["looks"] == pytest.approx(5.55, abs=0.02)
    assert core.equivalent_looks(mapped["scales"][1]["weights"]) == pytest.approx(4.6, rel=1e-3)
    assert mapped["dilation"] > 1.0 and mapped["noise_looks"] == pytest.approx(4.6)
    assert mapped["scales"][1]["factor"] > replica["scales"][1]["factor"]
    assert mapped["scales"][0]["factor"] == pytest.approx(replica["scales"][0]["factor"], rel=1e-12)     # the sample test is not moved
    h, hr = mapped["hull"], replica["hull"]
    assert hr["draws"] == round(hr["blocks"] * replica["scales"][1]["looks"])          # 51 x 5.55: the sub-blocks' looks
    assert h["draws"] == h["blocks"] * h["block_cells"] * mapped["samples_per_cell"] == 51 * 1 * 8
    assert h["factor"] > hr["factor"]
    _, same = _plans(template, 9.0)
    assert same["dilation"] == 1.0 and same["scales"][1]["factor"] == pytest.approx(replica["scales"][1]["factor"], rel=1e-12)
    with pytest.raises(ValueError, match="noise_model"):
        live.detector_plan(template, CFG, rows=ROWS, noise_looks=4.6)


def test_the_cell_means_threshold_holds_on_noise_tilted_across_the_band(template):
    """Fails before (the replica's looks): on compressed noise whose spectrum is tilted by about 6 dB across the band the
    cell mean exceeds the threshold the replica's weights give for 1e-3 more than twice as often; with the looks measured
    on the map the plan's threshold holds it (within 0.5 to 1.6 of what was asked). On white noise both hold."""
    p = 1e-3
    for tilt, replica_ok in ((0.0, True), (2.2, False)):
        x = _noise(template, tilt, 60, 2 ** 15, 11)
        cells = x[:, :x.shape[1] // K * K].reshape(x.shape[0], -1, K).mean(axis=2)
        looks = detect.rounded_looks(detect.map_cell_looks(cells.astype(np.float32), 50, 150, rows=ROWS))
        replica, mapped = _plans(template, looks)
        ratio = {}
        for name, plan in (("replica", replica), ("map", mapped)):
            thr = core.weighted_exponential_threshold(list(plan["scales"][1]["weights"]), ROWS, p)
            ratio[name] = float(np.mean(cells > thr)) / p
        assert 0.5 <= ratio["map"] <= 1.6, (tilt, looks, ratio)
        if replica_ok:
            assert 0.5 <= ratio["replica"] <= 1.6, (tilt, ratio)
        else:
            assert ratio["replica"] > 2.0, (tilt, looks, ratio)


def test_the_hulls_threshold_holds_on_white_compressed_noise(template):
    """Fails before (the sub-blocks' looks as draws): on white compressed noise, three rows, the mean of the 5 strongest of
    51 cells' strongest samples exceeds the threshold of the replica's top-K model for 1e-3 more than twice as often; with
    every sample a draw it holds (0.4 to 1.8 of what was asked)."""
    p = 1e-3
    x = _noise(template, 0.0, 30, 2 ** 15, 12)
    peak = x[:, :x.shape[1] // K * K].reshape(x.shape[0], -1, K).max(axis=2)
    w = 51
    windows = np.lib.stride_tricks.sliding_window_view(peak, w, axis=1)
    stat = np.partition(windows, w - 5, axis=2)[:, :, w - 5:].mean(axis=2).ravel()
    replica, mapped = _plans(template, 9.0)                       # the cell looks left as the replica's: the draws alone
    got = {}
    for name, plan in (("replica", replica), ("map", mapped)):
        thr = core.topk_gamma_threshold(int(plan["hull"]["draws"]), 5, float(ROWS), p)
        got[name] = float(np.mean(stat > thr)) / p
    assert got["replica"] > 2.0, got
    assert 0.4 <= got["map"] <= 1.8, got
