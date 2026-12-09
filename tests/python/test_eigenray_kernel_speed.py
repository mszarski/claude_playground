"""The eigenray tier's echoes are timed by the eigenrays' own delays (sonar-iiql, found 2026-12-09).

The synthesis kernel takes each eigenray as an apparent position and turns its distance back into time with the
RECORD's sound speed (libs/sim synth.cpp). The eigenray tier built those positions with the speed at the SOURCE depth, so
where the array sits in water slower or faster than the record's speed every echo landed early or late by
(c_source / c_record - 1) x range: Boston summer (WOA23), array at 10 m in water 6.5 m/s slower than the record's
1510.26 m/s, put the ship 35 m early at 8 km and 52 m at 12 km; the chain's leading edge then lay before every modelled
arrival. Held here: the apparent positions of `make_provider("eigenray", c_record, ...)` give back the eigenrays' delays
at the record's speed, and a provider made without the record's speed (tools, tests) keeps the source's speed as before.
"""
import numpy as np
import pytest

from gpusonar.sim.propagation import make_provider, two_way_paths

C_RECORD = 1510.0
ENV = {"depth": 80.0, "ssp_depth": [0.0, 10.0, 30.0, 80.0], "ssp_speed": [1510.0, 1503.5, 1480.0, 1468.0],
       "bottom_speed": 1650.0, "bottom_density": 1.9, "bottom_attenuation": 0.8}


def _provider():
    return make_provider("eigenray", C_RECORD, {"kernel_speed": "record", "environment": dict(ENV), "frequency": 5000.0, "max_range": 3200.0,
                                                "range_step": 20.0, "depth_step": 2.0})


def test_apparent_positions_reproduce_the_delays_at_the_record_speed():
    prov = _provider()
    tx = np.array([0.0, 0.0, 10.0])
    pts = np.array([[300.0, 2500.0, 4.0], [0.0, 3000.0, 40.0]])
    out = prov.eigenrays(tx, pts)
    assert out.sound_speed == C_RECORD                     # not the 1503.5 m/s at the source's 10 m
    q, p, amp, _, _ = two_way_paths(prov, tx, tx, pts, np.ones(len(pts), dtype=complex))
    kernel = (np.linalg.norm(q - tx, axis=1) + np.linalg.norm(p - tx, axis=1)) / C_RECORD
    back = prov.eigenrays(tx, pts)
    pairs = np.sort(np.concatenate([(out.delay[i][out.valid[i]][:, None] + back.delay[i][back.valid[i]][None, :]).ravel()
                                    for i in range(len(pts))]))
    assert len(kernel) == len(pairs)
    np.testing.assert_allclose(np.sort(kernel), pairs, rtol=0, atol=1e-9)


def test_a_provider_without_the_record_speed_keeps_the_source_speed():
    from gpusonar.sim.bellhop import OceanEnvironment
    from gpusonar.sim.own_rays import make_eigenray_provider
    prov = make_eigenray_provider(OceanEnvironment(**ENV), {"frequency": 5000.0, "max_range": 3200.0, "range_step": 20.0,
                                                           "depth_step": 2.0})
    out = prov.eigenrays(np.array([0.0, 0.0, 10.0]), np.array([[0.0, 2500.0, 4.0]]))
    assert out.sound_speed == pytest.approx(1503.5)


def test_where_the_speeds_agree_nothing_changes_bit_for_bit():
    """Isovelocity water (flank_12km's kind) or a source at the record's reference depth: the source's own speed is kept,
    so those scenes' paths, and records, are what they were."""
    from gpusonar.sim.bellhop import OceanEnvironment
    from gpusonar.sim.own_rays import make_eigenray_provider
    iso = dict(ENV, ssp_speed=[1496.82] * 4)
    opts = {"frequency": 5000.0, "max_range": 3200.0, "range_step": 20.0, "depth_step": 2.0}
    tx, pts = np.array([0.0, 0.0, 10.0]), np.array([[300.0, 2500.0, 4.0]])
    with_k = make_provider("eigenray", 1496.82, {"kernel_speed": "record", "environment": dict(iso), **opts})
    without = make_eigenray_provider(OceanEnvironment(**iso), dict(opts))
    a, b = with_k.eigenrays(tx, pts), without.eigenrays(tx, pts)
    assert a.sound_speed == b.sound_speed
    qa = two_way_paths(with_k, tx, tx, pts, np.ones(1, dtype=complex))
    qb = two_way_paths(without, tx, tx, pts, np.ones(1, dtype=complex))
    for x, y in zip(qa[:3], qb[:3]):
        np.testing.assert_array_equal(x, y)
