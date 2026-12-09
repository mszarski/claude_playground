"""Along-track ambiguity suppression in the SAS reconstruction (sonar-v6rn, docs/tasks/SAS_IMAGE_QUALITY.md section 12).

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
    assert np.all(np.diff(w[800:1340]) <= 1e-12)            # falls toward the edges of the fov 1.13 band (u 0.054)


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
    imaging; sonar-2djs measured -31 dB); with the default weight (level -20 dB) -36.1 dB and -40.3 dB (ours, sonar-v6rn,
    2026-12-09). The bound: at least 3.5 dB less copy energy, and under -34.5 dB."""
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
    main lobe widens from 1.84 cm to 2.35 cm with gallery imaging (1.12 x D/2; ours, sonar-v6rn, 2026-12-09). The bound
    is the tolerance stated for the default: within 1.2 x D/2 = 2.52 cm."""
    d = 0.002
    x = X0 + np.arange(-40, 41) * d
    pts = np.stack([x, np.full_like(x, Y0), np.full_like(x, BED)], axis=-1)[None]
    widths = {}
    for mode in ("none", "weight"):
        img = recon.sas_image(point, pts, ambiguity_suppression=mode, backend=HOST, **GALLERY)[0]
        widths[mode] = _half_power_width(img, d)
    print("along-track -3 dB width, cm:", {k: round(v * 100, 2) for k, v in widths.items()})
    assert widths["none"] == pytest.approx(0.020, abs=0.002)
    assert widths["weight"] < 1.2 * 0.021
    assert widths["weight"] >= widths["none"]


@pytest.mark.parametrize("device", ["cuda", "metal"])
def test_the_device_kernels_apply_the_same_weight(point, device):
    """CUDA runs the shared kernel header; Metal mirrors the weight in backproject_metal.metal. Both within the
    host-vs-device parity tolerance of test_multigpu.py (relative rms 1e-4)."""
    core = gs.core
    if device == "cuda" and not (core.cuda_compiled() and core.cuda_device_count() > 0):
        pytest.skip("no CUDA build or device")
    if device == "metal" and not (hasattr(core, "metal_available") and core.metal_available()):
        pytest.skip("no Metal build or device")
    backend = core.Backend.Cuda if device == "cuda" else core.Backend.Metal
    _, pts = _grid()
    pts = pts[::4, ::2]
    host = recon.sas_image(point, pts, backend=HOST, **GALLERY)
    dev = recon.sas_image(point, pts, backend=backend, **GALLERY)
    off = recon.sas_image(point, pts, backend=HOST, ambiguity_suppression="none", **GALLERY)
    scale = np.abs(host).max()
    assert np.sqrt(np.mean(np.abs(dev - host) ** 2)) / scale < 1e-4
    assert np.sqrt(np.mean(np.abs(dev - off) ** 2)) / scale > 1e-3      # the weight is applied on the device


def test_an_array_whose_lobe_sits_in_its_own_beam_is_left_as_it_was():
    """sas_auv: element, pitch and projector are all 4 cm, so the grating lobe falls where the transmit beam is still
    up at the band's edge (a/s = 1 there); the weight would widen the main lobe from 2.0 to 3.4 cm (1.7 x D/2,
    predicted; ours) and lost the minefield's sphere in a quick gallery run (-28 dB, sonar-v6rn). The default leaves
    such an array's image as it was, bit for bit, and says why."""
    # The generic array on stripmap_points' geometry (the scene itself took the MINSAS 120 model on 2026-12-09).
    cfg = load_scenario_config("stripmap_points", {"sonar": "sas_auv", "platform": {"velocity": [1.6, 0, 0]}})
    cfg["pings"]["count"] = 20
    cfg["scene"] = [{"type": "points", "positions": [[2.0, 41.0, 40.0]], "target_strength_db": 0.0}]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        records = run_scenario(cfg, backend=HOST).records
    recon.prepare(records, backend=HOST)
    width, half_d = recon.sas.predicted_width(records, recon.grating_spacing(records), -20.0, fov_factor=1.13,
                                             directivity_weight=False)
    assert width > 1.5 * half_d
    X, Y = np.meshgrid(np.linspace(1.0, 3.0, 41), np.linspace(40.5, 41.5, 21), indexing="ij")
    pts = np.stack([X, Y, np.full_like(X, 40.0)], axis=-1)
    stats = {}
    on = recon.sas_image(records, pts, backend=HOST, stats=stats)
    assert np.array_equal(on, recon.sas_image(records, pts, backend=HOST, ambiguity_suppression="none"))
    assert stats["ambiguity_suppression"]["applied"] is False
    assert "exceeds" in stats["ambiguity_suppression"]["reason"]
    forced = recon.sas_image(records, pts, backend=HOST, ambiguity_suppression={"max_widening": None})
    assert not np.array_equal(on, forced)


def test_the_width_model_matches_the_measured_minsas_widths(point):
    """predicted_width against the measured widths (gallery imaging: 1.84 cm without, 2.35 cm with the weight)."""
    du = recon.grating_spacing(point)
    w0, half_d = recon.sas.predicted_width(point, None, None, fov_factor=1.6, directivity_weight=True)
    w1, _ = recon.sas.predicted_width(point, du, -20.0, fov_factor=1.6, directivity_weight=True)
    assert half_d == pytest.approx(0.021, abs=0.0005)
    assert w0 == pytest.approx(0.0184, abs=0.001)
    assert w1 == pytest.approx(0.0235, abs=0.001)
    assert w1 < 1.2 * half_d


def test_adaptive_blend_removes_the_sas_auv_copy_without_widening_the_main_lobe():
    """sas_auv (minefield_sas geometry, 80 pings, exact navigation): a point's copy 7.8 m up the track holds -16.3 dB of
    its energy (peak -40.5 dB; ours, measured). The plain weight would cut it to -30.7 dB but widen the main lobe from
    2.05 to 3.42 cm, so the guard refuses it. The opt-in `adaptive` method keeps the full image where the local
    edge-look energy is a scatterer's own and the weighted image where a copy raises it: -32.2 dB measured, width
    unchanged. Bounds: copy energy at least 12 dB lower and under -28 dB; width within 3 % of the image without."""
    # The generic array on minefield_sas' geometry as it was measured (the scene took the MINSAS 120 model on 2026-12-09).
    cfg = load_scenario_config("minefield_sas", {"sonar": "sas_auv", "platform": {"velocity": [1.2, 0, 0]},
                                                 "pings": {"count": 80}})
    cfg["platform"].pop("motion", None)
    cfg["scene"] = [{"type": "points", "positions": [[5.0, 42.0, 40.0]], "target_strength_db": 0.0}]
    cfg["receiver"] = {"adc": False, "noise_rms": 0.0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        records = run_scenario(cfg, backend=HOST).records
    recon.prepare(records, backend=HOST)
    x, y = np.arange(3.0, 18.0, 0.02), np.arange(41.3, 42.7, 0.02)
    X, Y = np.meshgrid(x, y, indexing="ij")
    pts = np.stack([X, Y, np.full_like(X, 40.0)], axis=-1)
    offset = np.hypot(42.0, 15.0) * np.tan(np.arcsin(recon.grating_spacing(records)))
    energy, width = {}, {}
    xw = 5.0 + np.arange(-60, 61) * 0.002
    cut = np.stack([xw, np.full_like(xw, 42.0), np.full_like(xw, 40.0)], axis=-1)[None]
    for mode in ("none", "adaptive"):
        P = np.abs(recon.sas_image(records, pts, interp="linear", backend=HOST, ambiguity_suppression=mode)) ** 2
        energy[mode] = 10 * np.log10(P[np.abs(X - 5.0 - offset) < 2.5].sum() / P[np.abs(X - 5.0) < 1.2].sum())
        width[mode] = _half_power_width(recon.sas_image(records, cut, interp="linear", backend=HOST,
                                                        ambiguity_suppression=mode)[0], 0.002)
    print("sas_auv copy energy, dB:", {k: round(float(v), 1) for k, v in energy.items()},
          "width, cm:", {k: round(float(v) * 100, 2) for k, v in width.items()})
    assert -20.0 < energy["none"] < -12.0
    assert energy["adaptive"] < min(energy["none"] - 12.0, -28.0)
    assert width["adaptive"] == pytest.approx(width["none"], rel=0.03)
