"""Tests for range-dependent live chain (1.2.0 environment/section, both engines, Flank & FLS)."""

import numpy as np
import pytest

from gpusonar.sim.simulator import run_scenario


def test_simulator_records_available_sections_by_default():
    # Explicit opt-out suppresses even a known front.
    rec_off = run_scenario(
        "ssp_front_static_trial_2row",
        overrides={"pings": {"count": 1}, "propagation": {"n_beams": 401}, "record": {"environment_section": False}},
    ).records[0]
    assert rec_off.environment.section.empty()

    # With no record block the range-dependent profile is attached.
    rec_on = run_scenario(
        "ssp_front_static_trial_2row",
        overrides={"pings": {"count": 1}, "propagation": {"n_beams": 401}},
    ).records[0]
    sec = rec_on.environment.section
    assert not sec.empty()
    assert sec.n_bearings() == 1
    assert list(sec.range)[:3] == [0.0, 1200.0, 1400.0]
    assert sec.range[-1] > 1400.0
    assert len(sec.depth) == 8
    spd = np.asarray(sec.speed).reshape(sec.n_bearings(), len(sec.range), len(sec.depth))
    assert np.isclose(spd[0, 0, 0], 1500.0)
    assert np.isclose(spd[0, 2, 0], 1478.0)
    assert np.isclose(spd[0, -1, 0], 1478.0)

    # Identical synthetic echoes when section is merely attached to the record.
    np.testing.assert_array_equal(rec_off.samples.array, rec_on.samples.array)

    # FLS terraced bathymetry: bathymetry[B, R] captures terrace step; explicit opt-out stays empty.
    fls_off = run_scenario(
        "fls_120k_thermocline_terrace",
        overrides={"pings": {"count": 1}, "reverberation": [], "record": {"environment_section": False}},
    ).records[0]
    assert fls_off.environment.section.empty()

    fls_on = run_scenario(
        "fls_120k_thermocline_terrace",
        overrides={"pings": {"count": 1}, "reverberation": []},
    ).records[0]
    np.testing.assert_array_equal(fls_off.samples.array, fls_on.samples.array)
    fsec = fls_on.environment.section
    assert not fsec.empty()
    assert fsec.n_bearings() >= 1
    bathy = np.asarray(fsec.bathymetry).reshape(fsec.n_bearings(), len(fsec.range))
    assert float(bathy[0, 0]) == pytest.approx(60.0)
    assert np.min(bathy) == pytest.approx(46.0)
    assert float(bathy[0, -1]) == pytest.approx(52.0)


@pytest.mark.parametrize("scene,extra", [
    ("fls_120k_thermocline", {}),  # A local profile alone is not a range section.
    ("fls_120k_thermocline_terrace", {"environment": {"water_depth_known": False}}),
    ("ssp_front_static_trial_2row", {"environment": {"profile_known": False},
                                    "propagation": {"n_beams": 401}}),
])
def test_no_available_section_stays_absent_on_disk(scene, extra, tmp_path):
    import h5py
    import gpusonar as gs

    rec = run_scenario(scene, overrides={"pings": {"count": 1}, "reverberation": [], **extra}).records[0]
    assert rec.environment.section.empty()
    path = str(tmp_path / "no-section.h5")
    with gs.RecordWriter(path) as writer:
        writer.write(rec)
    with h5py.File(path, "r") as f:
        assert "section" not in f["pings/00000000/environment"]
    assert gs.RecordReader(path).read(0).environment.section.empty()


def test_simulator_record_environment_section_3d_bearing_plane():
    # Sloping planar bathymetry slices across azimuths when origin/plane varies in 2-D.
    recs = run_scenario(
        "fls_120k_thermocline_terrace",
        overrides={
            "bathymetry": {"plane": {"depth": 60.0, "slope": [0.05, 0.0]}},
            "reverberation": [],
            "pings": {"count": 1, "interval": 1.0},
            "record": {"environment_section": True},
        },
    ).records
    sec = recs[0].environment.section
    assert not sec.empty()
    assert sec.n_bearings() >= 8
    bathy = np.asarray(sec.bathymetry).reshape(sec.n_bearings(), len(sec.range))
    # Bearing 0 rad is +x (north, slope +0.05 => deepens); pi rad is -x (south => shallows).
    az = np.asarray(sec.azimuth)
    i_north = int(np.argmin(np.abs(az - 0.0)))
    i_south = int(np.argmin(np.abs(az - np.pi)))
    assert bathy[i_north, -1] > bathy[i_north, 0]
    assert bathy[i_south, -1] < bathy[i_south, 0]


def test_section_raytracer_cpp_python_and_1d_limit_parity():
    from gpusonar import _gpusonar as core
    from gpusonar import raytrace

    # 1. Exact 1-D limit: uniform across range agrees with closed-form ray_depth / ray_arrives.
    depths = [0.0, 20.0, 50.0, 100.0]
    speeds_1d = [1500.0, 1495.0, 1485.0, 1486.0]
    sec_1d = raytrace.Section2D([0.0, 1500.0], depths, [speeds_1d, speeds_1d], water_depth=100.0)
    z_1d = raytrace.ray_depth(30.0, 0.08, 2200.0, depths, speeds_1d, water_depth=100.0, sound_speed=1491.0)
    z_2d_cpp = raytrace.section_ray_depth(30.0, 0.08, 2200.0, sec_1d, sound_speed=1491.0)
    z_2d_py = raytrace.section_ray_depth_reference(30.0, 0.08, 2200.0, sec_1d, sound_speed=1491.0)
    assert abs(z_2d_cpp - z_1d) < 1e-12
    assert abs(z_2d_py - z_1d) < 1e-10

    # Force 2-D RK4 path (tiny 1e-11 speed perturbation) and check against exact 1-D closed form.
    spd_rk4 = [speeds_1d, [v + 1e-11 for v in speeds_1d]]
    sec_rk4 = raytrace.Section2D([0.0, 1500.0], depths, spd_rk4, water_depth=100.0)
    z_rk4_cpp = raytrace.section_ray_depth(30.0, 0.08, 2200.0, sec_rk4, sound_speed=1491.0)
    z_rk4_py = raytrace.section_ray_depth_reference(30.0, 0.08, 2200.0, sec_rk4, sound_speed=1491.0)
    assert abs(z_rk4_cpp - z_1d) < 1e-4
    assert abs(z_rk4_cpp - z_rk4_py) < 1e-11

    # 2. Range-dependent front + terraced sloping FLS bed: C++ == Python to ~1e-11.
    r_grid = [0.0, 90.0, 130.0, 210.0, 240.0, 400.0]
    z_grid = [0.0, 15.0, 35.0, 60.0]
    # Mixed cold/warm front + thermocline across range
    c_grid = [
        [1505.0, 1504.0, 1488.0, 1489.0],
        [1505.0, 1504.0, 1488.0, 1489.0],
        [1495.0, 1492.0, 1484.0, 1485.0],
        [1482.0, 1482.0, 1481.0, 1482.0],
        [1480.0, 1480.0, 1480.0, 1481.0],
        [1480.0, 1480.0, 1480.0, 1481.0],
    ]
    bathy = [60.0, 60.0, 46.0, 46.0, 52.0, 52.0]
    sec_rd = raytrace.Section2D(r_grid, z_grid, c_grid, bathymetry_m=bathy)

    for launch in (-0.30, -0.10, 0.05, 0.25, 0.40):
        q_py = raytrace.section_trace(sec_rd, 10.0, launch, 320.0, max_bounces=4)
        q_cpp = core.ray_trace_section(
            r_grid, z_grid, np.asarray(c_grid).ravel().tolist(), bathy, 0.0, 10.0, launch, 320.0, max_bounces=4
        )
        assert q_cpp["ok"] == q_py.ok
        assert q_cpp["n_surface"] == q_py.n_surface
        assert q_cpp["n_bottom"] == q_py.n_bottom
        assert abs(q_cpp["z"] - q_py.z) < 1e-11
        if q_py.ok:
            assert abs(q_cpp["time"] - q_py.time) < 1e-12
        else:
            assert np.isnan(q_cpp["time"]) and np.isnan(q_py.time)
        assert abs(q_cpp["s"] - q_py.s) < 1e-11

    for el in (-0.25, -0.05, 0.12):
        zd_cpp = raytrace.section_ray_depth(10.0, el, 260.0, sec_rd, sound_speed=1500.0)
        zd_py = raytrace.section_ray_depth_reference(10.0, el, 260.0, sec_rd, sound_speed=1500.0)
        assert abs(zd_cpp - zd_py) < 1e-11

    # 3. SectionRayFan with range-dependent bottom geoacoustics evaluates bounce range's R.
    # Iso-speed 1500 m/s over flat 50 m bed: 30 deg downward ray bounces at r ~ 30 / tan(30 deg) ~ 52 m (soft mud vs hard sand).
    r_geo = [0.0, 80.0, 120.0, 200.0]
    z_geo = [0.0, 50.0]
    c_iso = [[1500.0, 1500.0]] * 4
    # Near bed vs far bed: mud (weak R) at r<=80 vs hard basalt (strong R) at r>=120.
    arr_mud_near = core.section_ray_fan_arrivals(
        r_geo, z_geo, np.asarray(c_iso).ravel().tolist(), [50.0] * 4, 50.0, 20.0,
        [100.0], [20.0], 0.9, 181, 1, 10.0,
        [1450.0, 1450.0, 2200.0, 2200.0], [1.4, 1.4, 2.3, 2.3], [0.2, 0.2, 0.1, 0.1],
    )[0][0]
    arr_sand_near = core.section_ray_fan_arrivals(
        r_geo, z_geo, np.asarray(c_iso).ravel().tolist(), [50.0] * 4, 50.0, 20.0,
        [100.0], [20.0], 0.9, 181, 1, 10.0,
        [2200.0, 2200.0, 1450.0, 1450.0], [2.3, 2.3, 1.4, 1.4], [0.1, 0.1, 0.2, 0.2],
    )[0][0]
    b_mud = [a for a in arr_mud_near if a["n_bottom"] == 1]
    b_sand = [a for a in arr_sand_near if a["n_bottom"] == 1]
    assert len(b_mud) == 1 and len(b_sand) == 1
    assert b_mud[0]["has_bottom_refl"] and b_sand[0]["has_bottom_refl"]
    # Bounce happens at r = 50 m (inside r <= 80 m region), so hard near bed gives higher |bottom_refl|.
    assert abs(b_sand[0]["bottom_refl"]) > abs(b_mud[0]["bottom_refl"]) + 0.25


def test_range_mapper_profile_depth_sigma_and_coverage_sections():
    from gpusonar import _gpusonar as core
    from gpusonar import elevation, raytrace

    # 1. profile_depth_sigma_section: C++ == Python to ~1e-11
    r_grid = [0.0, 400.0, 800.0, 1500.0]
    z_grid = [0.0, 20.0, 50.0, 100.0]
    spd = [
        [1505.0, 1500.0, 1485.0, 1486.0],
        [1505.0, 1500.0, 1485.0, 1486.0],
        [1482.0, 1481.0, 1480.0, 1481.0],
        [1482.0, 1481.0, 1480.0, 1481.0],
    ]
    sig = [[0.6, 0.8, 1.2, 0.9]] * 4
    bathy = [100.0, 100.0, 85.0, 85.0]
    sec2d = raytrace.Section2D(r_grid, z_grid, spd, bathymetry_m=bathy)
    for nl in (False, True):
        s_cpp = core.profile_depth_sigma_section(
            30.0, 0.05, 1100.0, r_grid, z_grid, np.asarray(spd).ravel().tolist(),
            np.asarray(sig).ravel().tolist(), bathy, 100.0, 0.2, nl, 1495.0,
        )
        s_py = elevation.profile_depth_sigma_section(
            30.0, 0.05, 1100.0, sec2d, sig, 0.2, nonlinear=nl, sound_speed=1495.0,
        )
        assert abs(s_cpp - s_py) < 1e-10
        assert s_cpp > 0.0

    # 2. RangeMapper prepare_section / map_at_bearing: multi-sector bathymetry & speed section.
    rec = core.PingRecord()
    s = core.Samples()
    s.sample_rate = 10000.0
    s.center_frequency = 120000.0
    s.start_time = 0.05
    s.array = np.zeros((4, 6000), dtype=np.complex64)
    rec.samples = s
    env = core.Environment()
    env.sound_speed = 1500.0
    env.water_depth = 80.0
    env.profile_depth = z_grid
    env.profile_speed = spd[0]

    sec = core.EnvironmentSection()
    sec.azimuth = [0.0, float(np.pi)]  # north: front + shoaling bed; south: flat fast water + deep bed
    sec.range = r_grid
    sec.depth = z_grid
    spd_slow_b = [[1470.0, 1468.0, 1465.0, 1466.0]] * 4
    spd_fast_b = [[1520.0, 1518.0, 1515.0, 1516.0]] * 4
    sec.speed = np.asarray([spd_slow_b, spd_fast_b]).ravel().tolist()
    sec.sigma = [0.5] * (2 * 4 * 4)
    sec.bathymetry = [80.0, 75.0, 55.0, 55.0, 80.0, 80.0, 100.0, 100.0]
    env.section = sec
    rec.environment = env

    rm = core.LiveRangeMapper()
    assert rm.prepare_section(rec, 20.0, 80.0, sec, min_sigma_floor=0.5)
    r_n, corr_n, sig_n, st_n = rm.map_at_bearing(300.0, float("inf"), 0.0)
    r_s, corr_s, sig_s, st_s = rm.map_at_bearing(300.0, float("inf"), float(np.pi))
    assert st_n == "profile" and st_s == "profile"
    # Slower water along north places equal delay at shorter horizontal range than faster water along south.
    assert r_n < r_s
    assert corr_n < 0.0 and corr_s > 0.0
    assert sig_n > 0.0 and sig_s > 0.0

    # A new uncertainty field must not reuse the previous ping's cached sigma.
    sec.sigma = [3.] * len(sec.sigma)
    assert rm.prepare_section(rec, 20., 80., sec, min_sigma_floor=.5)
    r_next, _, sigma_next, _ = rm.map_at_bearing(300., float("inf"), 0.)
    assert r_next == r_n
    assert sigma_next > sig_n

    # 3. Coverage field on section: shoaling sloping bed vs deep bed changes coverage factor / shadow.
    ranges = [100.0, 250.0, 500.0]
    depths = [10.0, 30.0, 70.0]
    cf_n = core.coverage_field_section(sec, 0.0, 80.0, 15.0, 15.0, ranges, depths, 30000.0, 2000.0, 0.05, True, 1650.0, 1.9, 0.8, 4, 301)
    cf_s = core.coverage_field_section(sec, float(np.pi), 80.0, 15.0, 15.0, ranges, depths, 30000.0, 2000.0, 0.05, True, 1650.0, 1.9, 0.8, 4, 301)
    # Depth 70 m at range 500 m (idx = 2*3 + 2 = 8): North bed shoals to 55 m -> -inf (shadow/below bed); South bed deepens -> finite!
    assert cf_n["factor_db"][8] == float("-inf")
    assert np.isfinite(cf_s["factor_db"][8])




def _deploy(name):
    from pathlib import Path
    from gpusonar.config import load_yaml

    cfg = load_yaml(Path(__file__).resolve().parents[2] / "configs" / "deploy" / f"{name}.yaml")["chain"]
    return dict(cfg, backend="host")


@pytest.fixture(scope="module")
def fls_ping():
    from pathlib import Path

    scene = Path(__file__).parent / "data/scenes/fls_120k_live_thermocline.yaml"
    return run_scenario(str(scene)).records[0]


@pytest.mark.parametrize("deploy,scene", [
    ("flank_vehicle", "flank_12km"),
    ("fls_120k", None),
    ("fls_330k_3d", "fls_330k_3d_thermocline"),
])
def test_absent_section_preserves_deploy_reports(deploy, scene, fls_ping):
    from gpusonar.live import LiveChain

    rec = run_scenario(scene, overrides={"pings": {"count": 1}}).records[0] if scene else fls_ping
    assert rec.environment.section.empty()
    cfg = _deploy(deploy)
    for engine in ("python", "cpp"):
        reports = []
        for mode in ("off", "auto"):
            with LiveChain(dict(cfg, engine=engine, environment={"mode": mode})) as chain:
                report = chain.run([rec.copy()])[0]
                report.pop("processing_seconds", None)
                reports.append(report)
        assert reports[0] == reports[1]


def _section_ping(rec, delta, front=0.0):
    from gpusonar import _gpusonar as core

    ping = rec.copy()
    env = ping.environment
    sec = core.EnvironmentSection()
    sec.range = [0., 200.]
    sec.depth = [0., 60.]
    c = env.sound_speed + delta
    sec.speed = [c, c, c + front, c + front]
    sec.sigma = [1.] * 4
    sec.bathymetry = [60., 55.]
    env.section = sec
    ping.environment = env
    return ping


def test_live_guard_refresh_and_file_priority(fls_ping, tmp_path):
    import json
    from gpusonar.live import LiveChain

    c = fls_ping.environment.sound_speed
    path = tmp_path / "water.json"
    path.write_text(json.dumps(dict(range_m=[0, 200], depth_m=[0, 60], speed_m_s=[[c, c], [c, c]])))
    cfg = dict(_deploy("fls_120k"), environment={"mode": "auto", "file": str(path)},
               bearings_deg=[-10., 40., 0.4])
    outputs = []
    for engine in ("python", "cpp"):
        pings = [_section_ping(fls_ping, d) for d in (0., 4., 7.)] + [fls_ping.copy()]
        for i, ping in enumerate(pings):
            ping.metadata.sequence = i
            ping.transmit.time_ns += i * 10**9
        with LiveChain(dict(cfg, engine=engine)) as chain:
            reports = chain.run(pings)
        rows = []
        for report, check, source in zip(reports, ["consistent", "widened", "fallback", "consistent"],
                                         ["record"] * 3 + ["config"], strict=True):
            assert report["detections"]
            d = max(report["detections"], key=lambda det: det["snr_db"])
            assert d["environment_section"] == source
            assert d["environment_check"] == check
            rows.append([d["environment_misfit_m_s"], d["environment_misfit_sigma_m_s"], d["range_m"]])
        outputs.append(rows)
    a, b = map(np.asarray, outputs)
    np.testing.assert_allclose(a[:, :2], b[:, :2], atol=1e-9, rtol=0)
    # Full detection centroids use the end-to-end 5 cm tolerance in test_live_cpp.
    for output in (a, b):
        assert output[1, 2] - output[0, 2] > 0.3
        np.testing.assert_allclose(output[2:, 2], output[0, 2], atol=1e-6, rtol=0)
    np.testing.assert_allclose(a[:, 2], b[:, 2], atol=0.05, rtol=0)


def test_section_imaging_delays_match_horizontal_integral(fls_ping):
    """In vertically uniform water the direct horizontal delay is integral dr/c(r)."""
    from gpusonar import _gpusonar as core
    from gpusonar.recon.fls import array_frame

    c = fls_ping.environment.sound_speed
    origin = array_frame(fls_ping)[0]
    points = np.asarray([origin + [150., 0., 0.], origin - [150., 0., 0.]])
    sec = _section_ping(fls_ping, 0., 20.).environment.section
    single = core.LiveImagingProfile(sec, 60., 0.).table(fls_ping, points)
    assert single["excess"].ndim == 3
    sec.azimuth = [0., np.pi]
    sec.speed = list(sec.speed) + [c, c, c - 20., c - 20.]
    sec.sigma = list(sec.sigma) * 2
    sec.bathymetry = list(sec.bathymetry) * 2
    multi = core.LiveImagingProfile(sec, 60., 0.).table(fls_ping, points)
    assert multi["excess"].shape == (2,) + single["excess"].shape
    np.testing.assert_array_equal(multi["excess"][0], single["excess"])
    np.testing.assert_array_equal(multi["dsin"][0], single["dsin"])
    i = round((origin[2] - multi["z0"]) / multi["dz"])
    k = round(150 / multi["dr"])
    for a, slope in enumerate([.1, -.1]):
        expected = np.log1p(slope * 150 / c) / slope - 150 / c
        assert multi["excess"][a, 0, i, k] == pytest.approx(expected, abs=1e-8)


def test_guard_sigma_and_reset(fls_ping):
    from gpusonar import _gpusonar as core

    state = core.LiveEnvironmentSection({})
    for delta, active, floor in [(0., True, 0.), (4., True, 4.), (7., False, 0.), (0., True, 0.)]:
        assert state.update(_section_ping(fls_ping, delta), 0., 0., 24., 200.) == active
        assert state.sigma_floor == pytest.approx(floor, abs=1e-9)
    assert not state.update(fls_ping, 0., 0., 24., 200.)
    assert state.report_json() == ""


@pytest.mark.parametrize("backend", ["host", "cuda"])
def test_bearing_section_through_both_engines(fls_ping, backend):
    from gpusonar import _gpusonar as core
    from gpusonar.live import LiveChain

    if backend == "cuda" and not core.cuda_available():
        pytest.skip("CUDA device required")
    cfg = dict(_deploy("fls_120k"), bearings_deg=[-10., 40., .4], range_mapping={"mode": "flat"})
    ping = _section_ping(fls_ping, 0., 20.)
    sec = ping.environment.section
    sec.azimuth = [0., np.pi]
    sec.speed = list(sec.speed) + list(_section_ping(fls_ping, 0., -20.).environment.section.speed)
    sec.sigma = list(sec.sigma) * 2
    sec.bathymetry = list(sec.bathymetry) * 2
    ping.environment.section = sec
    results = []
    for engine, device in [("python", "host"), ("cpp", backend)]:
        with LiveChain(dict(cfg, engine=engine, backend=device)) as chain:
            r = chain.run([ping.copy()])[0]
            assert chain.imaging_profile
            d = max(r["detections"], key=lambda det: det["snr_db"])
            assert d["environment_check"] == "consistent"
            results.append([d["range_m"], d["bearing_deg"], d["snr_db"]])
    np.testing.assert_allclose(*results, atol=.05, rtol=0)


def test_ladder_uses_current_section_and_guard_floor(fls_ping):
    from gpusonar import _gpusonar as core

    state = core.LiveEnvironmentSection({})
    ladder = core.SoundSpeedLadder({})
    c = fls_ping.environment.sound_speed
    for delta in [0., 4., 0.]:
        assert state.update(_section_ping(fls_ping, delta), 0., 0., 24., 200.)
        profile = state.ladder_profile(ladder, 0., 24., c, 60., .05)
        assert profile["rung"] == "section"
        assert profile["check"] == ("widened" if delta else "consistent")
        np.testing.assert_allclose(profile["speed"], c + delta, rtol=0, atol=1e-9)
        np.testing.assert_allclose(profile["sigma"], max(1., delta), rtol=0, atol=1e-9)


def test_rolled_fan_keeps_out_of_water_pixels(fls_ping):
    """A tilted map plane can cross the bed while a real echo remains in the beam."""
    from gpusonar import _gpusonar as core
    from gpusonar.recon.fls import array_frame

    sec = _section_ping(fls_ping, 0., 5.).environment.section
    origin = array_frame(fls_ping)[0]
    pts = np.asarray([origin + [150., 0., 45.]])
    prof = core.LiveImagingProfile(sec, 60., 0.)
    table = prof.table(fls_ping, pts)
    assert table["z0"] <= pts[0, 2] <= table["z0"] + (table["excess"].shape[1] - 1) * table["dz"]
    assert prof.fallbacks(fls_ping, pts) == 1
    assert not np.any(table["excess"]) and not np.any(table["dsin"])


@pytest.fixture(scope="module", params=[False, True], ids=["flat-surface", "wind"])
def ocean_front_record(request, tmp_path_factory):
    """Keep wind and site, reduce beam count and omit diffuse reverb for the handoff checks."""
    import gpusonar as gs
    from gpusonar.config import load_scenario_config

    wind = request.param
    tmp_path = tmp_path_factory.mktemp("front")
    name = "flank_12km_ocean_front" + ("_wind" if wind else "")
    cfg = load_scenario_config(name)
    assert cfg["environment"].get("water_depth") == 400.0
    assert (cfg["propagation"]["wind_speed"] > 0) == wind
    sim = run_scenario(name, overrides={"pings": {"count": 1}, "reverberation": [],
                                        "propagation": {"n_beams": 1005}})
    rec = sim.records[0]
    assert gs.validate(rec).ok
    sec = rec.environment.section
    assert sec.bundle_id == "simulator"
    assert sec.n_bearings() == 24
    assert sec.range[0] == 0 and sec.range[-1] >= 12800
    assert sec.depth[0] == 0 and sec.depth[-1] >= 400
    speed = np.asarray(sec.speed).reshape(24, len(sec.range), len(sec.depth))
    assert np.isfinite(speed).all() and np.ptp(speed[:, -1, 0]) > 1
    path = str(tmp_path / "front.h5")
    with gs.RecordWriter(path) as writer:
        writer.write(rec)
    restored = gs.RecordReader(path).read(0)
    for ping in (rec, rec.copy(), restored):
        assert ping.environment.water_depth == 400
        np.testing.assert_array_equal(ping.samples.array, rec.samples.array)
        for key in ("range", "depth", "azimuth", "speed", "bathymetry", "sigma", "bundle_id", "provenance"):
            np.testing.assert_array_equal(getattr(ping.environment.section, key), getattr(sec, key))
    return restored


def test_ocean_front_record_handoff(ocean_front_record):
    from gpusonar import core

    rec = ocean_front_record
    state = core.LiveEnvironmentSection({})
    assert state.update(rec, *rec.rx_positions().mean(axis=0), 12800.)
    assert state.active
    np.testing.assert_array_equal(state.section.speed, rec.environment.section.speed)


@pytest.mark.parametrize("engine,backend", [("cpp", "cuda"), ("cpp", "host"), ("python", "host")])
def test_ocean_front_record_reaches_live_engines(ocean_front_record, engine, backend):
    import gpusonar as gs
    from gpusonar.live import LiveChain

    if backend == "cuda" and not gs.core.cuda_available():
        pytest.skip("CUDA device required")
    with LiveChain(dict(_deploy("flank_vehicle"), engine=engine, backend=backend)) as live:
        detections = live.run([ocean_front_record.copy()])[0]["detections"]
        assert live.imaging_profile
        assert detections
        for d in detections:
            assert d["environment_section"] == "record"
            assert d["environment_check"] == "consistent"
            assert d["range_mapping_source"] == "section"
            assert d["range_mapping_bed"] == "record"
            assert d["range_mapping"] != "flat_no_bed"


def test_section_tables_follow_demand():
    from gpusonar import core

    rec = core.PingRecord()
    samples = core.Samples()
    samples.sample_rate = 10000.
    samples.start_time = .05
    samples.array = np.zeros((4, 6000), dtype=np.complex64)
    rec.samples = samples
    env = core.Environment()
    env.sound_speed = 1500.
    rec.environment = env
    sec = core.EnvironmentSection()
    sec.azimuth = [0., 1., 2., 3.]
    sec.range = [0., 400., 800., 1500.]
    sec.depth = [0., 20., 50., 100.]
    sec.speed = np.repeat([1500., 1470., 1520., 1520.], 16).tolist()
    sec.sigma = np.repeat([1., 1., 1., 3.], 16).tolist()
    mapper = core.LiveRangeMapper()
    assert mapper.prepare_section(rec, 20., 80., sec)
    assert mapper.depths == [20., .5, 79.5]
    assert mapper.ready_bearings == 0
    speeds = sec.speed
    sec.speed = [1500.] * 64  # deferred tracing must own the prepared water

    def lookup(angle):
        return mapper.map_at_bearing(300., np.inf, angle)

    mid = lookup(1.5)
    assert mapper.ready_bearings == 3  # bearing 3 shares bearing 2's table
    slow, fast = lookup(1.), lookup(2.)
    assert slow[0] < 300. < fast[0]
    assert mid[0] == pytest.approx((slow[0] + fast[0]) / 2)
    assert lookup(3.)[2] > fast[2]
    sec.speed = speeds
    assert mapper.prepare_section(rec, 20., 80., sec)
    assert mapper.builds == 1 and mapper.ready_bearings == 3
    assert lookup(-.1) == pytest.approx(lookup(2 * np.pi - .1))
    assert mapper.ready_bearings == 4
    assert mapper.table()["depths"] == mapper.depths


def test_section_step_at_range_knots_and_depth_crossings():
    """Retrying a shortened step must use the correct side of every range knot."""
    from gpusonar import core, raytrace

    ranges = [0., 20., 40., 60., 80.]
    depths = [0., 5., 10., 15., 20.]
    speed = [[1500. + (i % 2) * 6. - j * (1. + i) for j in range(5)] for i in range(5)]
    bed = [20., 18., 16., 18., 20.]
    section = raytrace.Section2D(ranges, depths, speed, bathymetry_m=bed)
    for angle in (-.39, .34):
        for end in (39.99999, 40., 40.00001, 80., 95.):
            ref = raytrace.section_trace(section, 10., angle, end, max_bounces=8)
            got = core.ray_trace_section(ranges, depths, np.ravel(speed).tolist(), bed,
                                         0., 10., angle, end, max_bounces=8)
            assert got["ok"] and ref.ok
            assert (got["n_surface"], got["n_bottom"]) == (ref.n_surface, ref.n_bottom)
            np.testing.assert_allclose([got["time"], got["z"], got["s"]],
                                       [ref.time, ref.z, ref.s], rtol=0., atol=1e-11)


def test_section_coverage_auto_workers_match_serial(fls_ping):
    from gpusonar import core, coverage

    ping = _section_ping(fls_ping, 0., 12.)
    state = core.LiveEnvironmentSection({})
    origin = tuple(ping.rx_positions().mean(axis=0))
    assert state.update(ping, *origin, 200.)
    opt = coverage.cpp_options(_deploy("flank_vehicle")["coverage"])
    water = coverage.water([0., 60.], [ping.environment.sound_speed] * 2)

    def compute(workers):
        cov = core.Coverage(dict(opt, n_own=2, n_ranges=8, ray_fan=64, reverb_rings=16,
                                 reverb_max_bounces=3, workers=workers))
        cov.set_pd_table([-10., 10., 30.], [0., .5, 1.])
        report = cov.update(ping, origin, 60., water, state, 0.)
        assert '"recommend"' in report
        return report

    assert compute(0) == compute(1)


def test_section_change_refreshes_depth_candidates(fls_ping):
    """Same local speed and bed, different distant water. All depth trials must refresh."""
    from gpusonar import core, coverage

    ping = fls_ping.copy()
    origin = tuple(ping.rx_positions().mean(axis=0))
    speed = ping.environment.sound_speed
    water = coverage.water([0., 60.], [speed, speed])
    opt = coverage.cpp_options(_deploy("flank_vehicle")["coverage"])

    def picture():
        cov = core.Coverage(dict(opt, n_own=3, n_ranges=12, ray_fan=96, reverb_rings=16,
                                 reverb_max_bounces=2, workers=1, range_first=50., range_last=300.))
        cov.set_pd_table([48., 50., 52.], [0., .5, 1.])
        return cov

    def evaluate(cov, shift):
        sec = core.EnvironmentSection()
        sec.range = [0., 100., 400.]
        sec.depth = [0., 10., 30., 60.]
        sec.speed = [speed] * 4 + [speed + shift * z for z in (0., .2, .5, 1.)] * 2
        sec.sigma = [1.] * 12
        sec.bathymetry = [60.] * 3
        ping.environment.section = sec
        state = core.LiveEnvironmentSection({})
        assert state.update(ping, *origin, 400.)
        return cov.update(ping, origin, 60., water, state, 0.)

    reused = picture()
    original = evaluate(reused, 25.)
    updated = evaluate(reused, -25.)
    assert reused.refreshed() and original != updated
    assert updated == evaluate(picture(), -25.)


@pytest.mark.parametrize("angle", [-.62, -.17, -.009, .009, .17, .62])
def test_section_crossing_matches_full_bisection(angle):
    """The accelerated crossing and near-tangent fallback agree with the Python solver."""
    from gpusonar import core, raytrace

    ranges = [0., 170., 340., 510.]
    depths = np.arange(0., 105., 5.).tolist()
    speed = [[1500. + 4. * np.sin(.002 * r + .1 * z) for z in depths] for r in ranges]
    bed = [100., 83., 90., 92.]
    section = raytrace.Section2D(ranges, depths, speed, bathymetry_m=bed)
    ref = raytrace.section_trace(section, 23., angle, 480., max_bounces=12)
    got = core.ray_trace_section(ranges, depths, np.ravel(speed).tolist(), bed, 0., 23., angle, 480.,
                                 max_bounces=12)
    assert got["ok"] and ref.ok
    assert (got["n_surface"], got["n_bottom"]) == (ref.n_surface, ref.n_bottom)
    np.testing.assert_allclose([got["time"], got["z"], got["s"]],
                               [ref.time, ref.z, ref.s], rtol=0., atol=1e-11)


@pytest.mark.parametrize("suffix", [".yaml", ".yml", ".json"])
def test_environment_file_reads_exponents_as_numbers(tmp_path, suffix):
    from gpusonar.live import load_environment_bundle

    path = tmp_path / ("profile" + suffix)
    path.write_text('{"section":{"speed":[1.5e3,1501],"sigma":[1e-3,1e-3]}}', encoding="utf-8")
    assert load_environment_bundle(path) == {"speed": [1500.0, 1501], "sigma": [0.001, 0.001]}
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_environment_bundle(path)
