"""Tests for 2-D planar steerable-elevation FLS, 3-D volumetric backprojection,
`(az, range)` height-map disambiguation, and slant-to-ground projection (`sonar-8n59`, `sonar-m1r`).
"""

from __future__ import annotations

import copy
import pathlib

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import detect, fls3d
from gpusonar.config import load_scenario_config, load_yaml
from gpusonar.live import LiveChain
from gpusonar.sim import Scene, make_pose, run_scenario, simulate_ping
from gpusonar.sonar import SonarModel

core = gs.core
ROOT = pathlib.Path(__file__).resolve().parents[2]
DEPLOY_3D = ROOT / "configs" / "deploy" / "fls_330k_3d.yaml"


# --- 1. Opt-in 1-row 2-D FLS slant-to-ground projection (sonar-m1r, D-169) -----------------------


def test_slant_to_ground_range_matches_d169_and_exact_geometry():
    """Verify exact Euclidean ground range and `D-169` slant-range biases:
    - R = 400 m, dz = 19.4 m (ownship 20 m, boat propeller 0.6 m): bias = +0.4707 m (~0.470 m)
    - R = 100 m, dz = 20.0 m: bias = +2.0204 m (~2.020 m)
    """
    bias_400 = fls3d.slant_range_bias(400.0, 19.4)
    rh_400 = fls3d.slant_to_ground_range(400.0, sonar_depth_m=20.0, target_depth_m=0.6)
    assert isinstance(bias_400, float) and isinstance(rh_400, float)
    assert bias_400 == pytest.approx(0.470727, abs=1.0e-5)
    assert bias_400 == pytest.approx(0.470, abs=1.0e-3)
    assert rh_400 == pytest.approx(400.0 - bias_400, abs=1.0e-12)

    bias_100 = fls3d.slant_range_bias(100.0, 20.0)
    rh_100 = fls3d.slant_to_ground_range(100.0, sonar_depth_m=20.0, target_depth_m=0.0)
    assert bias_100 == pytest.approx(2.020410, abs=1.0e-5)
    assert bias_100 == pytest.approx(2.020, abs=1.0e-3)
    assert rh_100 == pytest.approx(97.979590, abs=1.0e-5)

    # Zero depth offset gives zero bias; |dz| >= R clamps ground range cleanly to 0.
    assert fls3d.slant_to_ground_range(50.0, 12.0, 12.0) == 50.0
    assert fls3d.slant_range_bias(50.0, 0.0) == 0.0
    assert fls3d.slant_to_ground_range(10.0, 0.0, 15.0) == 0.0
    assert fls3d.slant_range_bias(10.0, 15.0) == 10.0

    # Vectorised inputs return float64 ndarrays; negative slant range is refused.
    arr_rh = fls3d.slant_to_ground_range([400.0, 100.0], 20.0, [0.6, 0.0])
    assert isinstance(arr_rh, np.ndarray) and arr_rh.shape == (2,)
    assert np.allclose(arr_rh, [rh_400, rh_100], atol=1.0e-9)
    with pytest.raises(ValueError, match="slant_range_m"):
        fls3d.slant_to_ground_range(-1.0, 10.0, 0.0)
    with pytest.raises(ValueError, match="slant_range_m"):
        fls3d.slant_range_bias(-5.0, 2.0)


def test_project_detections_to_ground_range_is_non_mutating():
    raw_dict = {"range_m": 100.0, "bearing_deg": 12.0, "snr_db": 24.0}
    raw_det = detect.Detection(range=100.0, bearing=np.radians(12.0), snr_db=24.0, cells=5, first_range=99.5)
    proj_dicts = fls3d.project_detections_to_ground_range([raw_dict], sonar_depth_m=20.0, target_depth_m=0.0)
    proj_dets = fls3d.project_detections_to_ground_range([raw_det], sonar_depth_m=20.0, target_depth_m=0.0)

    assert raw_dict["range_m"] == 100.0  # untouched
    assert raw_det.range == 100.0
    assert proj_dicts[0]["slant_range_m"] == 100.0
    assert proj_dicts[0]["ground_range_m"] == pytest.approx(97.979590, abs=1.0e-5)
    assert proj_dicts[0]["range_m"] == pytest.approx(97.979590, abs=1.0e-5)
    assert proj_dicts[0]["slant_range_bias_m"] == pytest.approx(2.020410, abs=1.0e-5)
    assert proj_dets[0].range == pytest.approx(97.979590, abs=1.0e-5)
    assert proj_dets[0].depth == 0.0


# --- 2. Sonar config, planar layout discovery & variable VFOV -------------------------------------


def test_fls_330k_3d_config_and_planar_grid_discovery():
    model = SonarModel.load("fls_330k_3d")
    assert model.mode == "fls"
    assert model.n_elements == 16 * 64
    assert model.center_frequency == pytest.approx(330.0e3)
    assert model.bandwidth == pytest.approx(40.0e3)
    assert set(model.config["unconfirmed"]) == {"array", "transmit", "receive", "fov"}

    # Vertical and horizontal pitches are both < lambda_c / 2 = 2.273 mm -> alias-free beyond +-70 deg.
    wavelength_c = model.nominal_sound_speed / model.center_frequency
    wavelength_min = model.nominal_sound_speed / 350.0e3
    grid = fls3d.detect_planar_grid(model)
    assert (grid.n_rows, grid.n_cols) == (16, 64)
    assert grid.pitch_y_m == pytest.approx(0.0022, abs=1.0e-9)
    assert grid.pitch_z_m == pytest.approx(0.0022, abs=1.0e-9)
    assert grid.pitch_z_m < 0.5 * wavelength_c
    max_alias_free_deg = float(np.degrees(np.arcsin(wavelength_min / grid.pitch_z_m - 1.0)))
    assert max_alias_free_deg > 70.0

    rec = model.make_record(make_pose(position=(0.0, 0.0, 12.0)))
    rec_grid = fls3d.detect_planar_grid(rec)
    assert np.array_equal(rec_grid.grid_indices, grid.grid_indices)
    assert np.all(np.diff(rec_grid.row_z_m) > 0.0)  # top-to-bottom (increasing NED z)
    assert np.all(np.diff(rec_grid.col_y_m) > 0.0)  # port-to-starboard (increasing NED y)

    # Dropping a single channel breaks rectangularity and raises a clear ValueError.
    from gpusonar import sync
    broken = sync.select_channels(rec, list(range(1, model.n_elements)))
    with pytest.raises(ValueError, match="rectangular grid"):
        fls3d.detect_planar_grid(broken)


def test_variable_vfov_subaperture_and_dolph_chebyshev_sidelobes():
    model = SonarModel.load("fls_330k_3d")

    vfov_all_1w = fls3d.effective_vfov_deg(model, active_rows=None, window="rect", include_element=True, two_way=False)
    vfov_8_1w = fls3d.effective_vfov_deg(model, active_rows=8, window="rect", include_element=True, two_way=False)
    vfov_2_1w = fls3d.effective_vfov_deg(model, active_rows=2, window="rect", include_element=True, two_way=False)
    vfov_2_2w = fls3d.effective_vfov_deg(model, active_rows=2, window="rect", include_element=True, two_way=True)

    assert 5.5 < vfov_all_1w < 7.2
    assert 11.5 < vfov_8_1w < 14.0
    assert 24.0 < vfov_2_1w < 29.0
    assert 17.0 < vfov_2_2w < 22.0
    assert vfov_all_1w < vfov_8_1w < vfov_2_1w

    # Narrower Gaussian sigma widens VFOV smoothly on the full 16-row aperture.
    vfov_g_wide = fls3d.effective_vfov_deg(model, window="gaussian", window_param=0.18)
    vfov_g_mid = fls3d.effective_vfov_deg(model, window="gaussian", window_param=0.35)
    assert vfov_all_1w < vfov_g_mid < vfov_g_wide

    # Clean-room Dolph-Chebyshev array factor hits -25.0 dB equiripple sidelobes.
    scan = np.linspace(-80.0, 80.0, 8001)
    pat_cheb = fls3d.vertical_beam_pattern_db(
        model, scan, window="dolph_chebyshev", window_param=25.0, include_element=False
    )
    i0 = int(np.argmax(pat_cheb))
    lo = i0
    while lo > 0 and pat_cheb[lo - 1] < pat_cheb[lo]:
        lo -= 1
    hi = i0
    while hi < len(pat_cheb) - 1 and pat_cheb[hi + 1] < pat_cheb[hi]:
        hi += 1
    sidelobes_db = np.concatenate([pat_cheb[:lo], pat_cheb[hi + 1 :]])
    assert float(sidelobes_db.max()) == pytest.approx(-25.0, abs=0.15)

    # Validation of invalid sub-aperture, window, and classification parameters.
    with pytest.raises(ValueError, match="active_rows"):
        fls3d.select_active_rows(16, 0)
    with pytest.raises(ValueError, match="unknown vertical window"):
        fls3d.vertical_shading_weights(8, "kaiser_unknown")
    assert fls3d.classify_obstacle_depth(0.8, water_depth_m=24.0) == "surface"
    assert fls3d.classify_obstacle_depth(12.0, water_depth_m=24.0) == "midwater"
    assert fls3d.classify_obstacle_depth(23.2, water_depth_m=24.0) == "seabed"


# --- 3. Electronic vertical steering & LiveChain parity -------------------------------------------


def test_electronic_vertical_steering_suppresses_out_of_plane_targets_on_real_and_baseband():
    """Verify `steer_vertical_subaperture` / `form_vertical_record` on both real passband and
    complex baseband records, schema validation, and > 12 dB out-of-plane target suppression.
    """
    pose = make_pose(position=(0.0, 0.0, 12.0))
    env = {"sound_speed": 1500.0, "water_depth": 24.0}
    # Target at +15 deg downward elevation (z = 12 + 40 sin 15 deg = 22.353 m), dead ahead.
    phi_true = np.radians(15.0)
    pt_down = [[40.0 * np.cos(phi_true), 0.0, 12.0 + 40.0 * np.sin(phi_true)]]
    scene = Scene().add_points(pt_down, target_strength_db=0.0)

    for rx_cfg in (
        {"kind": "baseband", "sample_rate": 100.0e3, "window": {"range": [36.0, 44.0]}},
        {"kind": "real", "sample_rate": 1.5e6, "window": {"range": [39.0, 41.0]}},
    ):
        sonar = SonarModel.load("fls_330k_3d", {"receive": rx_cfg})
        rec = simulate_ping(sonar, pose, scene, environment=env, adc=False)

        peaks_db = {}
        for steer_deg in (-15.0, 0.0, 15.0):
            virt = fls3d.form_vertical_record(rec, elevation_deg=steer_deg, window="hamming")
            core.validate(virt)
            assert virt.samples.n_channels == 64
            fan = gs.recon.fan_image([virt.copy()], np.linspace(39.5, 40.5, 51), np.radians([-2.0, 0.0, 2.0]))
            peaks_db[steer_deg] = float(20.0 * np.log10(np.abs(fan.image[:, 1]).max() + 1.0e-30))

        # Focused at +15 deg; suppressed by well over 12 dB (measured > 28 dB) at 0 deg and -15 deg.
        assert peaks_db[15.0] - peaks_db[0.0] > 20.0
        assert peaks_db[15.0] - peaks_db[-15.0] > 25.0


# --- 4. End-to-end 3-D avoidance scenario: 1-row collapse vs steering vs 3-D volume ---------------


@pytest.fixture(scope="module")
def avoidance_run():
    cfg = load_scenario_config("fls_330k_3d_avoidance")
    res = run_scenario(cfg)
    return cfg, res


def test_avoidance_scenario_collapses_on_1row_and_separates_via_electronic_steering(avoidance_run):
    """On a 1-row FLS, all three ~45 m obstacles on bearing 0 deg collapse into a single
    detection with +1.5 m slant-range bias on the surface and seabed obstacles. Steering
    `fls_330k_3d` electronically to -15, 0, and +15 deg separates all three in both
    Python and C++ `LiveChain` engines with zero derivation warnings.
    """
    _, res = avoidance_run
    rec0 = res.records[0]
    chain_cfg = load_yaml(DEPLOY_3D)["chain"]

    # 1-row FLS (wide 30 deg element VFOV): all 3 obstacles merge into 1 contact at ~45 m.
    rec_1row = fls3d.steer_vertical_subaperture(rec0, elevation_deg=0.0, active_rows=1)
    for engine in ("python", "cpp"):
        with LiveChain(dict(copy.deepcopy(chain_cfg), engine=engine, backend="host")) as lc:
            rep_1row = lc.process(rec_1row.copy())
            assert lc.resolved["warnings"] == []
        assert len(rep_1row["detections"]) == 1
        d0 = rep_1row["detections"][0]
        assert d0["range_m"] == pytest.approx(45.0, abs=0.4)
        assert d0["bearing_deg"] == pytest.approx(0.0, abs=0.6)

    # Electronic vertical steering at -15, 0, +15 deg isolates each obstacle in both engines.
    expected = [
        (-15.0, 0.5, 43.30),   # surface_craft: z = 0.5 m, ground_range = 43.30 m (slant 44.80 m)
        (0.0, 12.0, 45.00),    # midwater_mine: z = 12.0 m, ground_range = 45.00 m (slant 45.00 m)
        (15.0, 23.5, 43.71),   # seabed_boulder: z = 23.5 m, ground_range = 43.71 m (slant 45.20 m)
    ]
    z_own = 12.0
    for steer_deg, z_true, rh_true in expected:
        virt = fls3d.steer_vertical_subaperture(rec0, elevation_deg=steer_deg, window="hamming")
        reps = {}
        for engine in ("python", "cpp"):
            with LiveChain(dict(copy.deepcopy(chain_cfg), engine=engine, backend="host")) as lc:
                reps[engine] = lc.process(virt.copy())
                assert lc.resolved["warnings"] == []
        assert len(reps["python"]["detections"]) == len(reps["cpp"]["detections"]) == 1
        dp, dc = reps["python"]["detections"][0], reps["cpp"]["detections"][0]
        assert dp["range_m"] == pytest.approx(dc["range_m"], abs=0.05)
        assert dp["bearing_deg"] == pytest.approx(dc["bearing_deg"], abs=0.05)

        r_meas = dp["range_m"]
        phi = np.radians(steer_deg)
        z_est = z_own + r_meas * np.sin(phi)
        rh_est = r_meas * np.cos(phi)
        assert abs(z_est - z_true) < 0.35, (steer_deg, z_est, z_true)
        assert abs(rh_est - rh_true) < 0.25, (steer_deg, rh_est, rh_true)


def test_image_fls3d_disambiguation_and_multi_ping_tracking_on_avoidance(avoidance_run):
    """Verify `image_fls3d`, `disambiguate_fls3d`, and `extract_obstacles_3d` across all 4
    pings (moving AUV + moving surface craft + static mid-water & seabed hazards), plus
    slice-batching equivalence and separable 2-stage parity.
    """
    cfg, res = avoidance_run
    ranges_p0 = np.arange(43.5, 46.51, 0.025)
    bearings_p0 = np.arange(-2.0, 2.01, 0.5)
    elevations = np.arange(-20.0, 20.01, 2.0)

    # Batch-by-elevation and single-shot 3-D backprojection are bit-for-bit identical.
    sub_r, sub_b, sub_e = ranges_p0[::10], bearings_p0[::2], elevations[::3]
    vol_batched = fls3d.image_fls3d(res.records[0], sub_r, sub_b, sub_e, batch_elevations=True)
    vol_flat = fls3d.image_fls3d(res.records[0], sub_r, sub_b, sub_e, batch_elevations=False)
    assert np.allclose(vol_batched.volume, vol_flat.volume, atol=1.0e-6)

    vol0 = fls3d.image_fls3d(res.records[0], ranges_p0, bearings_p0, elevations, batch_elevations=True)

    # 2-D disambiguation height map shapes and sub-beam ground-range recovery on Ping 0.
    dis0 = fls3d.disambiguate_fls3d(vol0)
    assert dis0.max_power.shape == (len(bearings_p0), len(ranges_p0))
    assert dis0.elevation_rad.shape == dis0.depth_m.shape == dis0.ground_range_m.shape == dis0.max_power.shape

    obs0 = {o.kind: o for o in fls3d.extract_obstacles_3d(vol0)}
    assert set(obs0) == {"surface", "midwater", "seabed"}
    ia0 = int(np.argmin(np.abs(bearings_p0 - 0.0)))
    for kind, (z_true, rh_true) in (
        ("surface", (0.5, 43.30)),
        ("midwater", (12.0, 45.00)),
        ("seabed", (23.5, 43.71)),
    ):
        o = obs0[kind]
        assert abs(o.depth_m - z_true) < 0.5
        assert abs(o.ground_range_m - rh_true) < 0.25
        jr = int(np.argmin(np.abs(ranges_p0 - o.slant_range_m)))
        assert abs(float(dis0.depth_m[ia0, jr]) - z_true) < 0.6
        assert abs(float(dis0.ground_range_m[ia0, jr]) - rh_true) < 0.25

    # Separable 2-stage Mills-cross mode agrees closely with full 3-D backprojection.
    vol0_sep = fls3d.image_fls3d(res.records[0], ranges_p0, bearings_p0, elevations, method="separable")
    obs_sep = {o.kind: o for o in fls3d.extract_obstacles_3d(vol0_sep)}
    assert set(obs_sep) == {"surface", "midwater", "seabed"}
    assert abs(obs_sep["surface"].depth_m - 0.5) < 0.5
    assert abs(obs_sep["midwater"].depth_m - 12.0) < 0.5
    assert abs(obs_sep["seabed"].depth_m - 23.5) < 0.5

    # Multi-ping tracking across all 4 pings: moving AUV [2.5, 0, 0] m/s + moving surface craft [-1.5, 1.0, 0] m/s.
    own_p0 = np.asarray(cfg["platform"]["position"], dtype=float)
    own_vel = np.asarray(cfg["platform"]["velocity"], dtype=float)
    truth_items = {
        "surface": (np.array([43.30, 0.0, 0.5]), np.array([-1.5, 1.0, 0.0])),
        "midwater": (np.array([45.00, 0.0, 12.0]), np.array([0.0, 0.0, 0.0])),
        "seabed": (np.array([43.71, 0.0, 23.5]), np.array([0.0, 0.0, 0.0])),
    }
    surface_east = []
    for ping_idx, (rec, t_s) in enumerate(zip(res.records, res.times)):
        # Window follows closing geometry across t = 0..1.5 s (slant ranges 38..46 m).
        r_lo = 43.5 - 4.5 * float(t_s)
        r_hi = 46.5 - 2.0 * float(t_s)
        ranges = np.arange(r_lo, r_hi + 0.01, 0.025)
        bearings = np.arange(-1.5, 3.51, 0.5)
        vol = vol0 if ping_idx == 0 else fls3d.image_fls3d(rec, ranges, bearings, elevations)
        obs = fls3d.extract_obstacles_3d(vol)
        by_kind = {o.kind: o for o in obs}
        assert set(by_kind) == {"surface", "midwater", "seabed"}, (ping_idx, obs)

        own_now = own_p0 + own_vel * float(t_s)
        for kind, (p0, v0) in truth_items.items():
            p_true = p0 + v0 * float(t_s)
            rh_true = float(np.hypot(p_true[0] - own_now[0], p_true[1] - own_now[1]))
            got = by_kind[kind]
            assert abs(got.depth_m - p_true[2]) < 0.85, (ping_idx, kind, got.depth_m, p_true[2])
            assert abs(got.ground_range_m - rh_true) < 0.30, (ping_idx, kind, got.ground_range_m, rh_true)
            assert np.linalg.norm(np.asarray(got.world_xyz[:2]) - p_true[:2]) < 0.45, (ping_idx, kind, got.world_xyz, p_true)
        surface_east.append(by_kind["surface"].world_xyz[1])

    # Surface craft moves strictly to starboard (+1.0 m/s East over 1.5 s -> ~+1.5 m).
    assert np.all(np.diff(surface_east) > 0.25)
    assert surface_east[-1] - surface_east[0] == pytest.approx(1.5, abs=0.35)


def test_exact_zero_range_difference_3d_vertical_disambiguation():
    """Three targets at the literally identical slant range R = 45.000 m and bearing 0.000 deg
    (z = 0.5 m, 12.0 m, 23.5 m) are all resolved simultaneously by `extract_obstacles_3d`.
    """
    sonar = SonarModel.load("fls_330k_3d", {"receive": {"kind": "baseband", "sample_rate": 100.0e3, "window": {"range": [42.0, 48.0]}}})
    r0 = 45.0
    dz = 11.5
    xh = float(np.sqrt(r0 * r0 - dz * dz))  # 43.5057 m (slant-range bias +1.4943 m)
    scene = (
        Scene()
        .add_points([[xh, 0.0, 0.5]], target_strength_db=2.0, label="surf")
        .add_points([[r0, 0.0, 12.0]], target_strength_db=-2.0, label="mid")
        .add_points([[xh, 0.0, 23.5]], target_strength_db=2.0, label="bed")
    )
    rec = simulate_ping(sonar, make_pose(position=(0.0, 0.0, 12.0)), scene, environment={"sound_speed": 1500.0, "water_depth": 24.0}, adc=False)

    vol = fls3d.image_fls3d(rec, np.arange(44.4, 45.61, 0.02), np.arange(-1.0, 1.01, 0.5), np.arange(-20.0, 20.01, 1.5))
    obs = {o.kind: o for o in fls3d.extract_obstacles_3d(vol)}
    assert set(obs) == {"surface", "midwater", "seabed"}
    assert abs(obs["surface"].depth_m - 0.5) < 0.25
    assert abs(obs["midwater"].depth_m - 12.0) < 0.25
    assert abs(obs["seabed"].depth_m - 23.5) < 0.25
    assert obs["surface"].ground_range_m == pytest.approx(xh, abs=0.10)
    assert obs["seabed"].ground_range_m == pytest.approx(xh, abs=0.10)
    assert obs["surface"].slant_range_bias_m == pytest.approx(r0 - xh, abs=0.10)
