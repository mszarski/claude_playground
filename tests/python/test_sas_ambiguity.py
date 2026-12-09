"""Along-track ambiguity suppression in the SAS reconstruction (sonar-v6rn, docs/tasks/SAS_IMAGE_QUALITY.md section 9).

The MINSAS receive array's elements are 2.27 cm apart, 5 wavelengths at 330 kHz: its grating lobe at
asin(wavelength / pitch) = 11.5 degrees lets every scatterer leave a defocused copy R tan(11.5 deg) up and down the
track (section 8; tests/python/test_sas_scene_realism.py holds the copy without suppression). The owner chose
suppression in processing (2026-12-08). `ambiguity_suppression: weight`, the default, weights each ping's look at a
pixel by s^2 rho^2 / (s^2 rho^2 + a^2): s the two-way azimuth pattern at the look, a the pattern at the grating lobes.
`none` is the image before, bit for bit."""

import warnings

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import recon
from gpusonar.config import load_scenario_config
from gpusonar.sim import run_scenario
from gpusonar.sonar import SonarModel

HOST = gs.core.Backend.Host
X0, Y0, BED = 20.0, 50.65, 40.0
GALLERY = dict(interp="linear", fov_factor=1.6, directivity_weight=True, replica_window="hamming")


def _strip(scene, pings=56):
    """The reduced survey strip of test_sas_scene_realism.py: leg 1 geometry, 56 pings, 50.5 to 54.5 m of range."""
    cfg = load_scenario_config("sas_minsas_survey")
    cfg["platform"]["legs"] = [{"start": [X0 - 0.544 * pings / 2, 0.0, 28.0], "heading_deg": 0.0, "pings": pings}]
    cfg["sonar_overrides"]["receive"]["window"] = {"range": [50.5, 54.5]}
    cfg["scene"] = scene
    cfg["receiver"] = {"adc": False, "noise_rms": 0.0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        records = run_scenario(cfg, backend=HOST).records
    recon.prepare(records, window="hamming", backend=HOST)
    return records


@pytest.fixture(scope="module")
def point():
    return _strip([{"type": "points", "positions": [[X0, Y0, BED]], "target_strength_db": 0.0}])


@pytest.fixture(scope="module")
def cloud():
    rng = np.random.default_rng(1)
    pts = np.column_stack([X0 + rng.uniform(-1.0, 1.0, 200), rng.uniform(50.3, 51.0, 200), np.full(200, BED)])
    return _strip([{"type": "points", "positions": pts.tolist(), "target_strength_db": -20.0}])


def _grid():
    x, y = np.arange(X0 - 2.0, X0 + 13.0, 0.02), np.arange(50.0, 51.4, 0.02)
    X, Y = np.meshgrid(x, y, indexing="ij")
    return X, np.stack([X, Y, np.full_like(X, BED)], axis=-1)


def _copy_db(P, X, offset):
    """(copy peak, copy energy) in dB against the object's: the copy region is +-2.5 m around the predicted offset."""
    main = np.abs(X - X0) < 1.2
    peak = 10 * np.log10(np.where(X - X0 > 3.0, P, 0.0).max() / P[main].max())
    energy = 10 * np.log10(P[np.abs(X - X0 - offset) < 2.5].sum() / P[main].sum())
    return peak, energy


def _offset(records):
    sonar = SonarModel.load("sas_minsas120")
    wavelength = float(records[0].environment.sound_speed) / sonar.center_frequency
    return np.hypot(Y0, 12.0) * np.tan(np.arcsin(wavelength / sonar.config["array"]["pitch"]))


def _half_power_width(v, step):
    p = np.abs(v) ** 2
    i = int(p.argmax())
    half = p[i] / 2
    a, b = i, i
    while a > 0 and p[a] > half:
        a -= 1
    while b < len(p) - 1 and p[b] > half:
        b += 1
    return (b - (half - p[b]) / (p[b - 1] - p[b]) - a - (half - p[a]) / (p[a + 1] - p[a])) * step


def test_grating_spacing_is_wavelength_over_pitch_and_none_without_a_lobe(point):
    du = recon.grating_spacing(point)
    wavelength = float(point[0].environment.sound_speed) / SonarModel.load("sas_minsas120").center_frequency
    assert du == pytest.approx(wavelength / 0.0226667, rel=1e-3)            # 0.199: 11.5 degrees
    one = [r.copy() for r in point[:2]]
    for r in one:
        geo = r.geometry
        geo.rx = [geo.rx[0]]
        r.geometry = geo
    assert recon.grating_spacing(one) is None


def test_the_weight_is_one_half_where_the_ambiguity_equals_the_level():
    bw_tx, bw_rx, du = 0.0952, 0.182, 0.199
    u = np.linspace(-0.08, 0.08, 1601)
    p = lambda v: np.sinc(0.886 * v / bw_tx) * np.sinc(0.886 * v / bw_rx)  # noqa: E731
    ratio_db = 20 * np.log10(np.hypot(p(u + du), p(u - du)) / np.abs(p(u)))
    w = recon.ambiguity_weight(u, bw_tx, bw_rx, du, -20.0)
    i = int(np.argmin(np.abs(ratio_db + 20.0)))
    assert w[i] == pytest.approx(0.5, abs=0.01)
    assert w[800] > 0.99                                    # broadside: the element null sits on the grating lobe
    assert np.all(np.diff(w[800:]) <= 1e-12)                # falls toward the band's edges


def test_the_kernel_applies_the_numpy_weight_ping_by_ping(point):
    """One ping: the weighted image over the unweighted is the weight at each pixel's transmit look, exactly."""
    rec = [point[28]]
    x = X0 + np.linspace(-4.0, 4.0, 41)
    pts = np.stack([x, np.full_like(x, Y0), np.full_like(x, BED)], axis=-1)
    du = recon.grating_spacing(point)
    plain = gs.core.backproject(rec, pts, interp="linear", backend=HOST)
    weighted = gs.core.backproject(rec, pts, interp="linear", backend=HOST, ambiguity=(du, 0.1))
    geo = rec[0].geometry
    tx_pos = np.asarray(geo.tx_pose.position) + np.asarray(gs.core.rotation_ned(*geo.tx_pose.rpy)) @ np.asarray(geo.tx.lever_arm)
    _, az, _ = recon.sas._element_axes(geo.tx.boresight)
    az_world = np.asarray(gs.core.rotation_ned(*geo.tx_pose.rpy)) @ az
    d = pts - tx_pos
    u = (d / np.linalg.norm(d, axis=1, keepdims=True)) @ az_world
    expect = recon.ambiguity_weight(u, geo.tx.beamwidth_az, geo.rx[0].beamwidth_az, du, -20.0)
    keep = np.abs(plain) > 1e-6 * np.abs(plain).max()
    assert keep.sum() > 20
    np.testing.assert_allclose(np.abs(weighted[keep]) / np.abs(plain[keep]), expect[keep], rtol=2e-3, atol=1e-6)


def test_none_is_the_image_before_bit_for_bit(point):
    _, pts = _grid()
    pts = pts[::10, ::5]
    sh = pts.shape[:2]
    before = gs.core.backproject(point, pts.reshape(-1, 3), interp="linear", fov_factor=1.6, directivity_weight=True,
                                 cull_block=16, grid_shape=sh, backend=HOST).reshape(sh)
    off = recon.sas_image(point, pts, ambiguity_suppression="none", backend=HOST, **GALLERY)
    assert np.array_equal(off, before)
    assert not np.array_equal(recon.sas_image(point, pts, backend=HOST, **GALLERY), before)   # the default weights


def test_suppression_removes_most_of_an_extended_objects_copy(cloud):
    """The 2 m x 0.7 m cloud's copy: energy -30.8 dB and peak -35.6 dB of the object without suppression (gallery
    imaging; sonar-2djs measured -31 dB); with the default weight BOUND_TODO."""
    X, pts = _grid()
    off = np.abs(recon.sas_image(cloud, pts, ambiguity_suppression="none", backend=HOST, **GALLERY)) ** 2
    on = np.abs(recon.sas_image(cloud, pts, backend=HOST, **GALLERY)) ** 2
    pk0, en0 = _copy_db(off, X, _offset(cloud))
    pk1, en1 = _copy_db(on, X, _offset(cloud))
    print("cloud copy: off peak", round(pk0, 1), "energy", round(en0, 1), "| on peak", round(pk1, 1), "energy", round(en1, 1))
    assert -36.0 < en0 < -24.0                    # the physics of test_sas_scene_realism.py, unchanged by 'none'
    assert en1 < en0 - 3.5
    assert en1 < -34.5


def test_suppression_keeps_the_along_track_resolution_near_half_the_projector(point):
    """Design resolution D/2 = 2.1 cm (the 4.2 cm projector). The weight narrows each pixel's processed band: the
    main lobe widens BOUND_TODO."""
    d = 0.002
    x = X0 + np.arange(-40, 41) * d
    pts = np.stack([x, np.full_like(x, Y0), np.full_like(x, BED)], axis=-1)[None]
    widths = {}
    for mode in ("none", "weight"):
        img = recon.sas_image(point, pts, ambiguity_suppression=mode, backend=HOST, **GALLERY)[0]
        widths[mode] = _half_power_width(img, d)
    print("along-track -3 dB width, cm:", {k: round(v * 100, 2) for k, v in widths.items()})
    assert widths["none"] == pytest.approx(0.020, abs=0.002)
    assert widths["weight"] < 1.4 * 0.021
    assert widths["weight"] >= widths["none"]
