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
