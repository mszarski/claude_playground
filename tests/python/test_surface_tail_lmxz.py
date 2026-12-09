"""sonar-lmxz: root causes and opt-in remedies for rough-surface time spreading and multipath tails.

1. Deep-target image_source second detection at 6 km (6047.7 m) and 12 km (12029.4 m):
   - Simulator side: `time_spread.max_spacing` adapts tap count to `ceil(span / max_spacing)` (capped at `max_taps`),
     eliminating the `taps=6` discrete-comb concentration artifact.
   - LiveChain side: `cfar.tail_span_m` (with `cfar.tail_decay_db`) causally absorbs weaker trailing multipath-tail
     groups on the same beam while keeping a second independent target 40 m behind resolved.
2. High-frequency FLS surface-voxel pinning (`fls_330k_transit`) and stern-cluster Swerling-1 fades (`fls_170k_traffic`):
   - `time_spread.coherence_length: "dahl"` computes anisotropic horizontal and vertical spatial coherence lengths
     `(2 d*_H, 2 d*_V)` from Dahl (2004) eqs. (7)-(9) (`confirmed`, JASA 115(2), p. 592) instead of a fixed 10 m cube.
3. Shallow 14-bounce CA-CFAR right-window self-masking (`flank_face_2row_shallow` ping 4 < 15.0 dB):
   - `cfar.background: "smallest_of"` uses an unbiased Gamma-looks Smallest-Of split-window estimator across Python and
     C++ (Host, CUDA, Metal) so +27 dB self-clutter in the far training window no longer inflates the background.
"""

import importlib.util
import os
import pathlib

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import detect, live
from gpusonar.config import load_scenario_config
from gpusonar.live import LiveChain
from gpusonar.sim import Scene, make_pose, run_scenario, simulate_ping
from gpusonar.sim.propagation import ImageSourceProvider
from gpusonar.sim.timespread import TimeSpreadProvider, boundary_parameters, dahl_coherence_lengths, wrap
from gpusonar.sonar import SonarModel

core = gs.core
ROOT = pathlib.Path(__file__).resolve().parents[2]
RUN_HEAVY_SCENES = core.cuda_available() or os.environ.get("GPUSONAR_LMXZ_SCENES") == "1"


def test_dahl_coherence_lengths_formula_and_simulator_engines():
    """Dahl (2004) eqs. (7)-(9) (`confirmed`): k d*_H = k d*_HL = (1 + RD / SD) / (S_L sin theta_g),
    k d*_V = (1 + RD / SD) / (S_L cos theta_g) with S_L = sqrt(mss); coherence volume (2 d*_HL)(2 d*_H)(2 d*_V)."""
    c = 1500.0
    mss = 0.014  # ~5 m/s wind long-wave mss
    sl = np.sqrt(mss)
    for f_hz in (12.0e3, 170.0e3, 330.0e3):
        sd, rd, g = 4.0, 2.0, np.radians(12.0)
        lh, lv = dahl_coherence_lengths(f_hz, c, g, mss, sd, rd)
        kw = 2.0 * np.pi * f_hz / c
        d_star_h = (1.0 + rd / sd) / (kw * sl * np.sin(g))
        d_star_v = (1.0 + rd / sd) / (kw * sl * np.cos(g))
        assert lh == pytest.approx(2.0 * d_star_h, rel=1e-12)
        assert lv == pytest.approx(2.0 * d_star_v, rel=1e-12)
        assert lv < lh  # at low grazing angles cos(g) >> sin(g), so vertical coherence is much tighter than horizontal

    # At 170-330 kHz, both horizontal and vertical coherence lengths are far below 10 m.
    lh_170, lv_170 = dahl_coherence_lengths(170.0e3, 1496.8, np.radians(8.0), 0.0185, 5.0, 0.2)
    lh_330, lv_330 = dahl_coherence_lengths(330.0e3, 1496.8, np.radians(8.0), 0.0185, 5.0, 0.2)
    assert 0.05 < lh_330 < lh_170 < 1.0
    assert 0.005 < lv_330 < lv_170 < 0.05

    surf = boundary_parameters({"wind_speed": 5.0}, surface=True)
    base = ImageSourceProvider(c, surface_z=0.0, bottom_z=None, max_order=1)
    with pytest.raises(ValueError, match="coherence_length"):
        TimeSpreadProvider(base, frequency=170.0e3, surface=surf, coherence_length="wrong")
    with pytest.raises(ValueError, match="coherence_length"):
        TimeSpreadProvider(base, frequency=170.0e3, surface=surf, coherence_length=0.0)

    # NumPy vs C++ simulator parity and sub-meter spatial decorrelation with coherence_length="dahl".
    sonar = SonarModel.load("fls_330k", {"receive": {"kind": "baseband", "sample_rate": 80.0e3, "window": {"range": [45.0, 75.0]}}})
    pose = make_pose(position=(0.0, 0.0, 2.0))
    pts = [(60.0, -2.0 + 0.5 * k, 0.2) for k in range(9)]  # 4 m span inside one 10 m voxel, across many Dahl voxels
    scene = Scene().add_points(pts, target_strength_db=-10.0)

    prov_def = wrap(ImageSourceProvider(c, surface_z=0.0, bottom_z=None, max_order=1),
                    {"surface": {"wind_speed": 5.0}, "seed": 7}, frequency=330.0e3)
    prov_10 = wrap(ImageSourceProvider(c, surface_z=0.0, bottom_z=None, max_order=1),
                   {"surface": {"wind_speed": 5.0}, "coherence_length": 10.0, "seed": 7}, frequency=330.0e3)
    rec_def = simulate_ping(sonar, pose, scene, provider=prov_def, environment={"sound_speed": c},
                            noise_rms=0.0, rng=np.random.default_rng(1))
    rec_10 = simulate_ping(sonar, pose, scene, provider=prov_10, environment={"sound_speed": c},
                           noise_rms=0.0, rng=np.random.default_rng(1))
    assert np.array_equal(rec_def.samples.array, rec_10.samples.array)  # default 10.0 m is bit-identical

    # Under coherence_length="dahl", nearby scatterers 0.5 m apart draw distinct tap realisations, and numpy == cpp.
    prov_dahl = wrap(ImageSourceProvider(c, surface_z=0.0, bottom_z=None, max_order=1),
                     {"surface": {"wind_speed": 5.0}, "coherence_length": "dahl", "seed": 7}, frequency=330.0e3)
    rays = prov_dahl.eigenrays(np.array([0.0, 0.0, 2.0]), np.asarray(pts))
    surf_mask = (rays.n_surface == 1) & rays.valid
    phases = [np.angle(rays.amplitude[i, surf_mask[i]][1]) for i in range(len(pts))]
    assert np.std(phases) > 0.3

    rec_np = simulate_ping(sonar, pose, scene, provider=wrap(
        ImageSourceProvider(c, surface_z=0.0, bottom_z=None, max_order=1, engine="numpy"),
        {"surface": {"wind_speed": 5.0}, "coherence_length": "dahl", "seed": 7}, frequency=330.0e3),
        environment={"sound_speed": c}, noise_rms=0.0, engine="numpy", rng=np.random.default_rng(1))
    if hasattr(core, "synthesize_into"):
        rec_cpp = simulate_ping(sonar, pose, scene, provider=wrap(
            ImageSourceProvider(c, surface_z=0.0, bottom_z=None, max_order=1, engine="cpp"),
            {"surface": {"wind_speed": 5.0}, "coherence_length": "dahl", "seed": 7}, frequency=330.0e3),
            environment={"sound_speed": c}, noise_rms=0.0, engine="cpp", rng=np.random.default_rng(1))
        np.testing.assert_allclose(rec_np.samples.array, rec_cpp.samples.array, rtol=1e-4, atol=1e-6)


def test_max_spacing_adapts_tap_count_and_preserves_simulator_parity():
    """`time_spread.max_spacing` raises the tap count on long tails up to `max_taps` while leaving shorter tails at `taps`."""
    c = 1500.0
    surf = boundary_parameters({"wind_speed": 5.0}, surface=True)
    base = ImageSourceProvider(c, surface_z=0.0, bottom_z=None, max_order=1)
    with pytest.raises(ValueError, match="max_spacing"):
        TimeSpreadProvider(base, frequency=5000.0, surface=surf, max_spacing=0.0)
    with pytest.raises(ValueError, match="max_taps"):
        TimeSpreadProvider(base, frequency=5000.0, surface=surf, taps=8, max_taps=4)

    src = np.array([0.0, 0.0, 225.0])
    dst_far = np.array([[300.0, 6000.0, 150.0]])
    dst_near = np.array([[0.0, 80.0, 15.0]])
    p_def = TimeSpreadProvider(base, frequency=5000.0, surface=surf, taps=6, seed=3)
    p_none = TimeSpreadProvider(base, frequency=5000.0, surface=surf, taps=6, max_spacing=None, seed=3)
    r_def = p_def.eigenrays(src, dst_far)
    r_none = p_none.eigenrays(src, dst_far)
    assert np.array_equal(r_def.delay, r_none.delay) and np.array_equal(r_def.amplitude, r_none.amplitude)
    assert r_def.delay.shape[1] == 2 * (1 + 6) and int(r_def.valid.sum()) == 2 + 6  # 1 direct + 1 coherent + 6 valid taps

    p_dense = TimeSpreadProvider(base, frequency=5000.0, surface=surf,
                                 taps=6, max_spacing=2.0e-3, max_taps=48, seed=3)
    r_dense_far = p_dense.eigenrays(src, dst_far)
    r_dense_near = p_dense.eigenrays(src, dst_near)
    assert int(r_dense_far.valid.sum()) > 20        # ~53 ms tail / 2 ms -> ~27 valid taps + 2 specular
    assert int(r_dense_near.valid.sum()) == 2 + 6   # short tail stays at taps = 6
    # Total expected energy is conserved between taps=6 and max_spacing=2 ms.
    e_def = np.mean([np.sum(np.abs(TimeSpreadProvider(base, frequency=5000.0, surface=surf, taps=6, seed=s)
                                   .eigenrays(src, dst_far).amplitude) ** 2)
                     for s in range(40)])
    e_dense = np.mean([np.sum(np.abs(TimeSpreadProvider(base, frequency=5000.0, surface=surf,
                                                        taps=6, max_spacing=2.0e-3, seed=s)
                                     .eigenrays(src, dst_far).amplitude) ** 2)
                       for s in range(40)])
    assert e_dense == pytest.approx(e_def, rel=0.05)


@pytest.mark.parametrize("range_m, ts_db", [(6000.0, 15.0), (12000.0, 36.0)])
def test_deep_target_rough_surface_tail_is_one_detection_with_max_spacing_or_tail_merge_and_two_targets_resolve(range_m, ts_db):
    """Controlled deep-target case (`z_own=225 m, z_target=150 m` on `flank_12km` in baseband with the site's default
    `wind_speed=5.0 m/s` left on):
    - Default (`taps=6`, `tail_span_m=0`) spawns the false trailing detection at ~6047.7 m / ~12029.4 m;
    - Opt-in `time_spread.max_spacing` gives 1 detection and 1 track on every ping on both engines;
    - Opt-in `cfar.tail_span_m=60.0` on the unchanged `taps=6` default records gives 1 detection and 1 track at the exact
      leading-edge range on both engines, while keeping two real targets 40 m apart resolved into 2 detections and 2 tracks."""
    def _make_cfg(positions, ts, extra_ts=None):
        cfg = load_scenario_config("flank_12km")
        cfg.pop("truth", None)
        cfg.pop("reverberation", None)
        cfg.pop("environment_overrides", None)
        cfg["fidelity"] = "image_source"
        cfg["propagation"] = {"surface_z": 0.0, "bottom_z": None, "max_order": 1}  # site's 5 m/s wind stays active
        if extra_ts:
            cfg["time_spread"] = extra_ts
        cfg["sonar_overrides"]["receive"].update(
            kind="baseband", sample_rate=8.0e3, window={"range": [range_m - 500.0, range_m + 500.0]}
        )
        cfg["platform"] = {"position": [0.0, 0.0, 225.0], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]}
        cfg["pings"] = {"count": 4, "interval": 18.0}
        cfg["scene"] = [{"type": "points", "label": "submerged", "positions": positions, "target_strength_db": ts}]
        return cfg

    chain_bearings = [-15.0, 15.0, 0.5]
    backend = "cuda" if core.cuda_available() else "host"
    rec_default = run_scenario(_make_cfg([[300.0, range_m, 150.0]], ts_db)).records
    with LiveChain({"bearings_deg": chain_bearings, "backend": backend, "engine": "cpp"}) as ch_def:
        reps_def = ch_def.run([r.copy() for r in rec_default])
    # Default spawns the trailing tail detection (~6047.7 m at 6 km, ~12029.4 m at 12 km).
    assert max(len(r["detections"]) for r in reps_def) >= 2
    lead_ranges = [r["detections"][0]["range_m"] for r in reps_def]

    # Remedy A (LiveChain side, on the unchanged default `taps=6` records): cfar.tail_span_m = 60.0.
    for engine in ("python", "cpp"):
        with LiveChain({"bearings_deg": chain_bearings, "backend": backend, "engine": engine,
                        "cfar": {"tail_span_m": 60.0, "tail_decay_db": 6.0}}) as ch_tm:
            reps_tm = ch_tm.run([r.copy() for r in rec_default])
        assert [len(r["detections"]) for r in reps_tm] == [1, 1, 1, 1], engine
        for r_rep, r_want in zip(reps_tm, lead_ranges):
            assert r_rep["detections"][0]["range_m"] == pytest.approx(r_want, abs=2e-3)
        assert len(reps_tm[-1]["tracks"]) == 1

    # Remedy B (Simulator side, default LiveChain): time_spread.max_spacing = 4.0e-3, max_taps = 18.
    rec_dense = run_scenario(_make_cfg([[300.0, range_m, 150.0]], ts_db,
                                       {"max_spacing": 4.0e-3, "max_taps": 18})).records
    for engine in ("python", "cpp"):
        with LiveChain({"bearings_deg": chain_bearings, "backend": backend, "engine": engine}) as ch_ms:
            reps_ms = ch_ms.run([r.copy() for r in rec_dense])
        assert [len(r["detections"]) for r in reps_ms] == [1, 1, 1, 1], engine
        assert len(reps_ms[-1]["tracks"]) == 1

    # Two-target resolution check: a second target 40 m behind of equal TS stays resolved even with tail_span_m = 60.0!
    rec_two = run_scenario(_make_cfg([[300.0, range_m, 150.0], [300.0, range_m + 40.0, 150.0]], ts_db,
                                     {"max_spacing": 4.0e-3, "max_taps": 18})).records
    for engine in ("python", "cpp"):
        with LiveChain({"bearings_deg": chain_bearings, "backend": backend, "engine": engine,
                        "cfar": {"tail_span_m": 60.0, "tail_decay_db": 6.0}}) as ch_two:
            reps_two = ch_two.run([r.copy() for r in rec_two])
        assert [len(r["detections"]) for r in reps_two] == [2, 2, 2, 2], engine
        assert len(reps_two[-1]["tracks"]) == 2


def test_smallest_of_cfar_matches_cpp_and_device_and_recovers_self_masked_shallow_2row_target():
    """Unbiased Smallest-Of CFAR matches between Python and C++ (Host and CUDA) to 1e-12, holds P_fa through
    live.detection_threshold_db / detection_probability, and lifts shallow multi-bounce 2-row self-masking by > 12 dB."""
    assert detect.smallest_of_mean_factor(1.0) == pytest.approx(0.5, abs=1e-15)
    assert detect.smallest_of_mean_factor(2.0) == pytest.approx(0.625, abs=1e-15)

    rng = np.random.default_rng(19)
    looks = 5.5
    cell_mean = rng.gamma(looks, 1.0 / looks, size=(24, 320)).astype(np.float32)
    py_bg, py_worth = detect.background(cell_mean, 20, 60, mode="smallest_of", train_looks_per_cell=looks)
    cpp_bg, cpp_worth = core.live_detector_background(cell_mean, 20, 60, mode="smallest_of", train_looks_per_cell=looks)
    np.testing.assert_allclose(py_bg, cpp_bg, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(py_worth, cpp_worth, rtol=1e-12, atol=1e-12)
    assert py_worth[160] == 60.0
    assert float(py_bg[:, 160].mean()) == pytest.approx(1.0, abs=0.05)

    # Host vs CUDA parity on core.live_multiscale_detect when CUDA is present.
    sonar = SonarModel.load("flank_static_2row", {
        # 8 per row, 16 channels: `array.count` (a key beside `layouts` wins over the chosen layout's). The test set
        # `layouts.two_rows.elements` until the key checker (sonar-6u7a) refused it: nothing read it, so it ran 2 x 32.
        "array": {"count": 8, "pitch": 0.15},
        "receive": {"kind": "baseband", "sample_rate": 8.0e3, "window": {"range": [2800.0, 3200.0]}},
        "transmit": {"waveform": {"type": "lfm", "source": None, "duration": 0.1}},
    })
    pose = make_pose(position=(0.0, 0.0, 30.0))
    tmpl = sonar.make_record(pose)
    tmpl.environment.sound_speed = 1500.0
    # On a 400 m window with default guard_m=100, train_m=300, half-windows are < train/2 so smallest_of falls back to mean:
    assert (live.detection_threshold_db({"cell_statistic": "multiscale", "cfar": {"background": "smallest_of"}}, record=tmpl, rows=2)
            == live.detection_threshold_db({"cell_statistic": "multiscale", "cfar": {"background": "mean"}}, record=tmpl, rows=2))
    # With guard_m=20, train_m=100, both half-windows are full (50 cells each) and smallest_of raises finite-training correction slightly:
    th_mean = live.detection_threshold_db({"cell_statistic": "multiscale", "cfar": {"guard_m": 20.0, "train_m": 100.0, "background": "mean"}},
                                          record=tmpl, rows=2)
    th_so = live.detection_threshold_db({"cell_statistic": "multiscale", "cfar": {"guard_m": 20.0, "train_m": 100.0, "background": "smallest_of"}},
                                        record=tmpl, rows=2)
    assert 0.0 < th_so - th_mean < 0.5

    if core.cuda_available():
        fine = rng.gamma(2.0, 0.5, size=(24, 320 * 8)).astype(np.float32)
        fine[12, 160 * 8 + 3] += 80.0
        cm = fine.reshape(24, 320, 8).mean(axis=2)
        bearings = list(np.radians(np.linspace(-30.0, 30.0, 24)))
        fine_r = list(2800.0 + 0.25 * np.arange(320 * 8))
        cell_r = list(2800.0 + 2.0 * np.arange(320) + 0.875)
        plan = core.live_detector_plan(tmpl, 320, 8, 0.25, bearings, 2, 20, 60, True,
                                       {"background": "smallest_of", "hull_span_m": 30.0, "merge_m": 10.0})
        h_out = core.live_multiscale_detect(fine, cm, fine_r, cell_r, bearings, 20, 60, plan, core.Backend.Host, 0, 0)
        d_out = core.live_multiscale_detect(fine, cm, fine_r, cell_r, bearings, 20, 60, plan, core.Backend.Cuda, 0, 0)
        np.testing.assert_allclose(h_out["background"], d_out["background"], rtol=1e-6, atol=1e-6)
        assert np.array_equal(h_out["flag"], d_out["flag"])
        assert len(h_out["detections"]) == len(d_out["detections"]) == 1

    # Shallow multi-bounce 2-row self-masking test on 16-ch 2-row Flank (~2 s on CPU).
    prov = wrap(ImageSourceProvider(1500.0, surface_z=0.0, bottom_z=100.0, bottom_coefficient=0.88, max_order=8),
                {"surface": {"wind_speed": 5.0}, "taps": 2, "seed": 11}, frequency=5000.0)
    scene = Scene().add_points([(200.0, 2980.0, 60.0)], target_strength_db=18.0)
    pings = []
    for k in range(3):
        prov.set_ping(10.0 * k)
        rec_p = simulate_ping(sonar, pose, scene, provider=prov, environment={"sound_speed": 1500.0},
                              noise_rms=1.0e-4, rng=np.random.default_rng(100 + k))
        rec_p.transmit.time_ns = int((1700000000.0 + 10.0 * k) * 1e9)
        pings.append(rec_p)
    base_chain = {"bearings_deg": [-25.0, 25.0, 1.0], "range_cell_m": 2.0,
                  "cfar": {"guard_m": 20.0, "train_m": 100.0}, "min_snr_db": 15.0,
                  "backend": "cuda" if core.cuda_available() else "host",
                  "elevation": {"gradient_sigma_per_s": 0.0, "water_depth": 100.0,
                                "sector_from_depth": {"bounces": 1, "margin_deg": 1.0}, "multipath_sigma": {}}}
    with LiveChain(dict(base_chain, engine="cpp")) as ch_m:
        reps_m = ch_m.run([r.copy() for r in pings])
    snrs_mean = [r["detections"][0]["snr_db"] if r["detections"] else 0.0 for r in reps_m]

    reps_so = {}
    for engine in ("python", "cpp"):
        cfg_so = dict(base_chain, engine=engine, cfar=dict(base_chain["cfar"], background="smallest_of"))
        with LiveChain(cfg_so) as ch_s:
            reps_so[engine] = ch_s.run([r.copy() for r in pings])
    snrs_so = [r["detections"][0]["snr_db"] for r in reps_so["cpp"]]
    assert all(len(r["detections"]) >= 1 for r in reps_so["cpp"])
    assert min(snrs_so) > max(snrs_mean) + 10.0 and min(snrs_so) > 25.0
    for a, b in zip(reps_so["python"], reps_so["cpp"]):
        da, db = a["detections"][0], b["detections"][0]
        assert da["range_m"] == pytest.approx(db["range_m"], abs=2e-3)
        assert da["snr_db"] == pytest.approx(db["snr_db"], abs=0.05)
        assert da["elevation_deg"] == pytest.approx(db["elevation_deg"], abs=0.05)
        assert da["depth_m"] == pytest.approx(db["depth_m"], abs=0.5)


@pytest.mark.skipif(not RUN_HEAVY_SCENES, reason="full FLS/288-ch scene checks run on CUDA or with GPUSONAR_LMXZ_SCENES=1")
def test_fls_330k_transit_passes_with_dahl_coherence_length():
    """`fls_330k_transit` (one of the 3 strict xfails under default `coherence_length=10 m`) passes every assertion of
    `test_realistic_scenes.py:166-168` when `time_spread.coherence_length: "dahl"` is enabled."""
    pytest.importorskip("matplotlib")
    spec = importlib.util.spec_from_file_location("gallery", ROOT / "tools" / "gallery.py")
    gallery = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gallery)
    backend = core.Backend.Cuda if core.cuda_available() else core.Backend.Host

    cfg = load_scenario_config("fls_330k_transit")
    gallery.QUICK["fls_330k_transit"](cfg)
    cfg["time_spread"] = dict(cfg.get("time_spread") or {}, coherence_length="dahl")
    fig, m = gallery.RUNNERS["fls_330k_transit"]("fls_330k_transit", cfg, backend, True)[:2]
    gallery.plt.close(fig)
    t = m["targets"]
    assert t["boat_under_way"]["tracked"] and t["boat_under_way"]["track_speed_m_s"] == pytest.approx(4.0, abs=1.2)
    assert t["mooring_buoy"]["tracked"] and t["mooring_buoy"]["track_speed_m_s"] < 0.6
    assert not t["pinnacle"]["tracked"]


@pytest.mark.skipif(not RUN_HEAVY_SCENES, reason="full FLS/288-ch scene checks run on CUDA or with GPUSONAR_LMXZ_SCENES=1")
def test_fls_170k_traffic_passes_all_seeds_with_dahl_coherence_length():
    """`fls_170k_traffic` (second strict xfail under default `coherence_length=10 m`) classifies `boat_closing` as
    `mover` on all 3 seeds and keeps `movers_not_on_a_moving_object <= 2` (`test_realistic_scenes.py:233-243`)."""
    pytest.importorskip("matplotlib")
    spec = importlib.util.spec_from_file_location("gallery", ROOT / "tools" / "gallery.py")
    gallery = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gallery)
    backend = core.Backend.Cuda if core.cuda_available() else core.Backend.Host

    total = 0
    for k in range(3):
        cfg = load_scenario_config("fls_170k_traffic")
        gallery.QUICK["fls_170k_traffic"](cfg)
        cfg["seed"] = int(cfg["seed"]) + k
        cfg["time_spread"] = dict(cfg.get("time_spread") or {}, coherence_length="dahl")
        fig, m = gallery.RUNNERS["fls_170k_traffic"]("fls_170k_traffic", cfg, backend, True)[:2]
        gallery.plt.close(fig)
        c = m["classification"]
        assert c["targets"]["boat_closing"]["kind"] == "mover", k
        total += c["movers_not_on_a_moving_object"]
    assert total <= 2


@pytest.mark.skipif(not RUN_HEAVY_SCENES, reason="full FLS/288-ch scene checks run on CUDA or with GPUSONAR_LMXZ_SCENES=1")
def test_flank_face_2row_shallow_passes_with_smallest_of_cfar():
    """`flank_face_2row_shallow` (third strict xfail: fourth ping drops to 14.71 dB < 15.0 dB under CA-CFAR self-masking)
    passes every wide and bounded assertion of `test_elevation.py:652-677` on both engines with `cfar.background: "smallest_of"`."""
    records = run_scenario("flank_face_2row_shallow").records
    backend = "cuda" if core.cuda_available() else "host"
    chain_base = {
        "bearings_deg": [-50.0, 50.0, 0.5],
        "range_cell_m": 2.0,
        "cfar": {"pfa": 1e-6, "guard_m": 20.0, "train_m": 100.0, "background": "smallest_of"},
        "min_snr_db": 15.0,
        "backend": backend,
        "tracker": {"range_sigma": 5.0, "bearing_sigma_deg": 1.0, "confirm_hits": 2, "max_misses": 2},
        "classify": {"min_speed": 1.0, "static_speed": 0.6, "max_fit_rms": 10.0, "multipath": None},
    }
    quiet = {"gradient_sigma_per_s": 0.0}

    def _run(cfg, engine):
        with LiveChain(dict(cfg, engine=engine)) as ch:
            return ch.run([r.copy() for r in records])

    def _strongest(rep):
        assert rep["detections"], rep
        return max(rep["detections"], key=lambda d: d["snr_db"])

    for engine in ("python", "cpp"):
        wide = _run(dict(chain_base, elevation=dict(quiet, water_depth=100.0)), engine)
        assert all(len(r["detections"]) >= 1 for r in wide), engine
        d = _strongest(wide[-1])
        assert d["elevation_ambiguous"] and len(d["elevation_alternatives_deg"]) >= 2, engine
        assert all(t["depth_m"] is None for t in wide[-1]["tracks"]), engine
        bounded = _run(dict(chain_base, elevation=dict(quiet, water_depth=100.0,
                                                       sector_from_depth={"bounces": 1, "margin_deg": 1.0},
                                                       multipath_sigma={})), engine)
        assert all(len(r["detections"]) >= 1 for r in bounded), engine
        d = _strongest(bounded[-1])
        assert not d["elevation_ambiguous"] and d["path"] == "direct", engine
        assert d["elevation_deg"] == pytest.approx(-0.57, abs=1.0) and d["depth_m"] == pytest.approx(60.0, abs=50.0), engine
        assert abs(d["depth_m"] - 60.0) <= 2.0 * d["depth_sigma_m"], engine
        track = bounded[-1]["tracks"][0]
        assert track["depth_m"] == pytest.approx(60.0, abs=36.0) and track["path"] == "direct", engine


@pytest.mark.skipif(os.environ.get("GPUSONAR_LMXZ_MEASURE") != "1",
                    reason="opt-in before/after measurement study (GPUSONAR_LMXZ_MEASURE=1)")
def test_measure_surface_tail_lmxz_study(tmp_path):
    """Run tools/surface_tail_lmxz_study.py on CUDA/Host and verify all strict-xfail vs opt-in invariants."""
    import json
    spec = importlib.util.spec_from_file_location("surface_tail_lmxz_study", ROOT / "tools" / "surface_tail_lmxz_study.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)

    data = study.run_study("cuda" if core.cuda_available() else "host")
    xf = data["strict_xfails_check"]
    assert xf["fls_330k_transit"] == {"default_passes": False, "opt_in_dahl_passes": True}
    assert xf["fls_170k_traffic_3seeds"] == {"default_passes": False, "opt_in_dahl_passes": True}
    assert xf["flank_face_2row_shallow"] == {"default_passes": False, "opt_in_smallest_of_passes": True}

    for key in ("6km", "12km"):
        d = data["deep_target_surface_tail"][key]
        assert max(d["single_target"]["default_taps6"]["counts_per_ping"]) >= 2
        assert d["single_target"]["remedy_tail_span_60m_on_default_records"]["counts_per_ping"] == [1, 1, 1, 1]
        assert d["single_target"]["remedy_max_spacing_4ms"]["counts_per_ping"] == [1, 1, 1, 1]
        assert d["single_target"]["remedy_max_spacing_2ms"]["counts_per_ping"] == [1, 1, 1, 1]
        assert d["two_equal_targets_40m_apart"]["max_spacing_4ms_plus_tail_span_60m"]["counts_per_ping"] == [2, 2, 2, 2]

    out_file = tmp_path / "surface_tail_lmxz.json"
    out_file.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    upload_path = os.environ.get("GPUSONAR_LMXZ_UPLOAD_PATH", "").strip()
    if upload_path and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi
        HfApi().upload_file(
            path_or_fileobj=str(out_file),
            path_in_repo=upload_path,
            repo_id="mszarski/gpusonar-ci",
            repo_type="dataset",
            commit_message="Upload temporary lmxz measurement JSON",
        )
    print("\nLMXZ_STUDY_JSON " + json.dumps(data, separators=(",", ":")) + "\n", flush=True)


def test_surface_tail_lmxz_doc_and_json_are_consistent():
    """Hold docs/tasks/SURFACE_TAIL_LMXZ.md and docs/tasks/surface_tail_lmxz.json consistent."""
    import json

    json_path = ROOT / "docs" / "tasks" / "surface_tail_lmxz.json"
    doc_path = ROOT / "docs" / "tasks" / "SURFACE_TAIL_LMXZ.md"
    assert json_path.is_file() and doc_path.is_file()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    doc = doc_path.read_text(encoding="utf-8")

    assert data["issue"] == "sonar-lmxz"
    assert data["cuda_device"] == "NVIDIA L4"
    assert data["hf_job_ids"] == {
        "diagnostic": "6b14ae0d5f905d98005dae62",
        "verification_and_measurement": "6b14ed175f905d98005ed27f",
    }
    for jid in data["hf_job_ids"].values():
        assert jid in doc

    # All 3 D-351 strict xfails pass on pre-D-351 flat water, fail under shipped defaults, and pass under opt-in remedies.
    assert data["fls_scenes"]["fls_330k_transit"]["quick_4ping"]["flat"]["passes_acceptance"] is True
    assert data["fls_scenes"]["fls_170k_traffic"]["quick_5seeds"]["flat"]["passes_3seed_acceptance"] is True
    assert data["flank_face_2row_shallow"]["flat_mean_cfar"]["passes_acceptance"] is True
    assert data["strict_xfails_check"] == {
        "fls_330k_transit": {"default_passes": False, "opt_in_dahl_passes": True},
        "fls_170k_traffic_3seeds": {"default_passes": False, "opt_in_dahl_passes": True},
        "flank_face_2row_shallow": {"default_passes": False, "opt_in_smallest_of_passes": True},
    }

    # Check key measured figures quoted in SURFACE_TAIL_LMXZ.md match the JSON.
    s330_flat = data["fls_scenes"]["fls_330k_transit"]["quick_4ping"]["flat"]["targets"]["boat_under_way"]["track_speed_m_s"]
    s330_def = data["fls_scenes"]["fls_330k_transit"]["quick_4ping"]["default_10m"]["targets"]["boat_under_way"]["track_speed_m_s"]
    s330_dahl = data["fls_scenes"]["fls_330k_transit"]["quick_4ping"]["dahl"]["targets"]["boat_under_way"]["track_speed_m_s"]
    sh_p4_so = data["flank_face_2row_shallow"]["rough_smallest_of_cfar"]["bounded"]["pings"][-1]["strongest_snr_db"]
    s120_dahl = data["cross_modality"]["fls_120k_transit"]["dahl"]["targets"]["boat_under_way"]["track_speed_m_s"]
    for token in (
        f"{s330_flat:.4f}",
        f"{s330_def:.4f}",
        f"{s330_dahl:.4f}",
        f"{sh_p4_so:.2f}",
        f"{s120_dahl:.4f}",
        "6047.66",
        "12029.35",
    ):
        assert token in doc, token

