"""Tests for range-dependent live chain (1.2.0 environment/section, both engines, Flank & FLS)."""

import numpy as np
import pytest

from gpusonar.sim.simulator import run_scenario


def test_simulator_record_environment_section_opt_in_flank_and_fls():
    # Opt-in off (default): ssp_front_static_trial_2row writes empty section.
    rec_off = run_scenario(
        "ssp_front_static_trial_2row",
        overrides={"pings": {"count": 1}, "propagation": {"n_beams": 401}},
    ).records[0]
    assert rec_off.environment.section.empty()

    # Opt-in on: ssp_front_static_trial_2row writes range-dependent 2-D speed section.
    rec_on = run_scenario(
        "ssp_front_static_trial_2row",
        overrides={"pings": {"count": 1}, "propagation": {"n_beams": 401}, "record": {"environment_section": True}},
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

    # FLS terraced bathymetry: bathymetry[B, R] captures terrace step; opt-in off stays empty.
    fls_off = run_scenario(
        "fls_120k_thermocline_terrace",
        overrides={"pings": {"count": 1}, "reverberation": []},
    ).records[0]
    assert fls_off.environment.section.empty()

    fls_on = run_scenario(
        "fls_120k_thermocline_terrace",
        overrides={"pings": {"count": 1}, "reverberation": [], "record": {"environment_section": True}},
    ).records[0]
    fsec = fls_on.environment.section
    assert not fsec.empty()
    assert fsec.n_bearings() >= 1
    bathy = np.asarray(fsec.bathymetry).reshape(fsec.n_bearings(), len(fsec.range))
    assert float(bathy[0, 0]) == pytest.approx(60.0)
    assert np.min(bathy) == pytest.approx(46.0)
    assert float(bathy[0, -1]) == pytest.approx(52.0)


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

    # 3. Coverage field on section: shoaling sloping bed vs deep bed changes coverage factor / shadow.
    ranges = [100.0, 250.0, 500.0]
    depths = [10.0, 30.0, 70.0]
    cf_n = core.coverage_field_section(sec, 0.0, 80.0, 15.0, 15.0, ranges, depths, 30000.0, 2000.0, 0.05, True, 1650.0, 1.9, 0.8, 4, 301)
    cf_s = core.coverage_field_section(sec, float(np.pi), 80.0, 15.0, 15.0, ranges, depths, 30000.0, 2000.0, 0.05, True, 1650.0, 1.9, 0.8, 4, 301)
    # Depth 70 m at range 500 m (idx = 2*3 + 2 = 8): North bed shoals to 55 m -> -inf (shadow/below bed); South bed deepens -> finite!
    assert cf_n["factor_db"][8] == float("-inf")
    assert np.isfinite(cf_s["factor_db"][8])


