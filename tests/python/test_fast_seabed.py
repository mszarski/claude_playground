"""The opt-in convolution synthesis of a seabed (`synthesis: convolution` on a `type: seafloor` item; sonar-43ov).

The fast path keeps the point bed's scatterers (the same draws) and puts their echoes into the record by impulse
trains and one convolution per element instead of the per-pair pulse kernel. These tests hold: the default is
unchanged; the scatterers and every other item are the same draws; the record agrees with the point kernel's on a
sparse bed to a stated error (one delay and one mid-band amplitude per pair, `ours`); shadows zero the bed; the
beam floor culls the same points; the unsupported cases refuse.
"""

import copy
import types

import numpy as np
import pytest

from gpusonar.config import load_scenario_config
from gpusonar.sim import fast_seabed, simulator
from gpusonar.sim.scene import build_scene


def _cfg(density=2.0, pings=2, extra=None):
    cfg = copy.deepcopy(load_scenario_config("sas_minsas_speckle", None, expand=False))
    cfg["platform"]["legs"] = [{"start": [2.0, 0.0, 28.0], "heading_deg": 0.0, "pings": pings}]
    cfg["scene"] = [{"type": "seafloor", "label": "seabed", "x_range": [0.0, 4.0], "y_range": [47.0, 53.0],
                     "depth": 40.0, "density": density, "lambert_mu_db": -27.0}] + list(extra or [])
    cfg["receiver"] = {"adc": False}
    return cfg


def _records(cfg, method):
    c = copy.deepcopy(cfg)
    c["scene"][0]["synthesis"] = method
    return np.array([r.samples.array for r in simulator.run_scenario(c).records])


def test_the_point_bed_is_the_default_and_unchanged():
    items = _cfg(50.0)["scene"]
    a = build_scene(copy.deepcopy(items), np.random.default_rng(3))
    items_p = copy.deepcopy(items)
    items_p[0]["synthesis"] = "points"
    b = build_scene(items_p, np.random.default_rng(3))
    assert np.array_equal(a.positions, b.positions) and np.array_equal(a.amplitudes, b.amplitudes)
    assert not a.fast_beds and not b.fast_beds


def test_the_convolution_bed_holds_the_same_draws_and_leaves_the_other_items_alone():
    cube = {"type": "box", "label": "cube", "min": [1.5, 49.5, 39.5], "max": [2.0, 50.0, 40.0], "density": 300.0, "mu_db": -8.0}
    items = _cfg(50.0, extra=[cube])["scene"]
    a = build_scene(copy.deepcopy(items), np.random.default_rng(3))
    items_c = copy.deepcopy(items)
    items_c[0]["synthesis"] = "convolution"
    b = build_scene(items_c, np.random.default_rng(3))
    n_bed = a.counts[0]
    assert len(b.fast_beds) == 1 and len(b.fast_beds[0]) == n_bed
    assert np.array_equal(b.fast_beds[0].positions, a.positions[:n_bed])
    assert np.array_equal(b.fast_beds[0].amplitudes, a.amplitudes[:n_bed])
    assert np.array_equal(b.positions, a.positions[n_bed:]) and np.array_equal(b.amplitudes, a.amplitudes[n_bed:])


def test_the_record_agrees_with_the_point_kernel_on_a_sparse_bed():
    # 48 scatterers over 4 m x 6 m: the record's error energy against the point kernel, relative to its energy.
    cfg = _cfg(2.0)
    a, b = _records(cfg, "points"), _records(cfg, "convolution")
    for k in range(len(a)):
        energy = np.sum(np.abs(a[k]) ** 2)
        assert energy > 0
        err_db = 10.0 * np.log10(np.sum(np.abs(a[k] - b[k]) ** 2) / energy)
        assert err_db < -50.0, err_db       # measured -59.4 and -59.0 dB (sonar-43ov)


def test_the_fine_grid_interpolation_is_exact_to_the_stated_floor():
    # One impulse at a fractional delay, convolved with a band-limited pulse: the cubic Lagrange spread on a grid of
    # SAMPLES_PER_CYCLE fine samples per cycle of the highest baseband frequency against the exactly delayed pulse.
    fs, U = 60.0e+3, 6
    f = np.fft.fftfreq(4096, 1.0 / (fs * U))
    band = np.abs(f) <= fs * U / fast_seabed.SAMPLES_PER_CYCLE
    rng = np.random.default_rng(0)
    pulse = np.fft.ifft(np.where(band, rng.standard_normal(4096) + 1j * rng.standard_normal(4096), 0.0))
    for frac in (0.13, 0.5, 0.91):
        w = fast_seabed._lagrange4(np.array(frac))
        h = np.zeros(4096, dtype=complex)
        h[[99, 100, 101, 102]] = w
        got = np.fft.ifft(np.fft.fft(h) * np.fft.fft(pulse))
        want = np.fft.ifft(np.fft.fft(pulse) * np.exp(-2j * np.pi * f / (fs * U) * (100 + frac)))
        assert 10.0 * np.log10(np.sum(np.abs(got - want) ** 2) / np.sum(np.abs(want) ** 2)) < -60.0


def test_a_shadowed_bed_returns_nothing():
    # A wall between the sonar and the whole bed: the point bed and the convolution bed both go silent.
    wall = {"type": "box", "label": "wall", "min": [-20.0, 40.0, 20.0], "max": [30.0, 40.5, 41.0], "density": 0.0,
            "mu_db": -60.0, "occlude": True}
    cfg = _cfg(5.0)
    c = copy.deepcopy(cfg)
    c["scene"][0]["synthesis"] = "convolution"
    scene = build_scene(c["scene"], np.random.default_rng(0))
    scene.occluders.append(("box", np.array(wall["min"]), np.array(wall["max"])))
    rec = simulator.run_scenario(c).records[0]
    stats = {}
    out = fast_seabed.add_fast_beds(rec, scene, simulator.make_provider("free_field", 1500.0),
                                    tx_position=np.array(rec.tx_position()), rx_reference=rec.rx_positions().mean(axis=0),
                                    absorption=(320.0e+3, 340.0e+3, [0.08] * 64), stats=stats)
    assert out is None and stats["points"] > 0 and stats["kept"] == 0


def test_the_beam_floor_culls_the_same_points_as_the_point_bed():
    cfg = _cfg(20.0, pings=1)
    cfg["scene"][0]["x_range"] = [-40.0, 40.0]
    calls = []
    orig = simulator.core.synthesize_into

    def counted(record, q, p, amp, *a, **k):
        calls.append(len(q))
        return orig(record, q, p, amp, *a, **k)
    simulator.core.synthesize_into = counted
    try:
        simulator.run_scenario(copy.deepcopy(cfg))
    finally:
        simulator.core.synthesize_into = orig
    c = copy.deepcopy(cfg)
    c["scene"][0]["synthesis"] = "convolution"
    stats = {}
    orig_add = fast_seabed.add_fast_beds

    def add(*a, **k):
        k["stats"] = stats
        return orig_add(*a, **k)
    fast_seabed.add_fast_beds = add
    try:
        simulator.run_scenario(c)
    finally:
        fast_seabed.add_fast_beds = orig_add
    assert stats["kept"] == calls[0] < stats["points"]


def test_unsupported_cases_refuse():
    with pytest.raises(ValueError, match="synthesis"):
        build_scene([{"type": "seafloor", "x_range": [0, 1], "y_range": [0, 1], "density": 1.0, "lambert_mu_db": -27.0,
                      "synthesis": "statistical"}], np.random.default_rng(0))
    cfg = _cfg(2.0, pings=1)
    cfg["scene"][0]["synthesis"] = "convolution"
    scene = build_scene(cfg["scene"], np.random.default_rng(0))
    rec = simulator.run_scenario(cfg).records[0]
    with pytest.raises(ValueError, match="free_field"):
        fast_seabed.add_fast_beds(rec, scene, types.SimpleNamespace(tier="image_source"), tx_position=np.zeros(3),
                                  rx_reference=np.zeros(3), absorption=(1.0, 2.0, [0.0] * 4))
    with pytest.raises(ValueError, match="still Lambert bed"):
        build_scene([dict(cfg["scene"][0], velocity=[0.1, 0.0, 0.0])], np.random.default_rng(0))


def test_the_cone_prefiltered_shadow_test_is_the_scene_s_own():
    from gpusonar.sim.scene import Scene
    scene = Scene()
    scene.occluders += [("sphere", np.array([2.0, 49.0, 39.5]), 0.5), ("box", np.array([0.5, 50.0, 39.2]), np.array([1.5, 50.6, 40.0])),
                        ("capsule", (np.array([2.5, 51.0, 39.8]), np.array([3.5, 52.0, 39.8])), 0.15)]
    rng = np.random.default_rng(1)
    pts = np.column_stack([rng.uniform(0.0, 4.0, 20000), rng.uniform(47.0, 53.0, 20000), np.full(20000, 40.0)])
    for sensor in (np.array([2.0, 0.0, 28.0]), np.array([-3.0, 1.0, 28.0])):
        want = scene.visible(sensor, pts)
        assert (~want).sum() > 100
        assert np.array_equal(fast_seabed._visible(scene, sensor, pts), want)
