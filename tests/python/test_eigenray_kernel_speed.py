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


def test_eigenray_kernel_speed_defaults_to_record_with_source_opt_out():
    opts = {"environment": dict(ENV), "frequency": 5000.0, "max_range": 3200.0, "range_step": 20.0, "depth_step": 2.0}
    tx, pts = np.array([0.0, 0.0, 10.0]), np.array([[0.0, 2500.0, 4.0]])
    default_prov = make_provider("eigenray", C_RECORD, dict(opts))
    source_prov = make_provider("eigenray", C_RECORD, {"kernel_speed": "source", **opts})
    assert default_prov.eigenrays(tx, pts).sound_speed == pytest.approx(C_RECORD)
    assert source_prov.eigenrays(tx, pts).sound_speed == pytest.approx(1503.5)


def test_profile_depth_sigma_is_monotonic_across_surface_bounce_caustic():
    """sonar-gb8x: at 5 km near a turning-point caustic (el=8.639 deg, own=225 m), larger profile sigma bounces off
    the sea surface z=0 and folds back toward z0. Sampling [-1, +1] and recording surface/bottom bounce excursions
    holds monotonicity (no_growth <= cast_here <= cast_10km) and C++ == Python parity."""
    import gpusonar as gs
    from gpusonar import elevation as el_mod
    depth = [0.0, 30.0, 70.0, 1000.0]
    speed = [1500.0, 1500.5, 1494.5, 1510.3]
    own_z, el_rad, sr, c_rec, g_sig = 225.0, float(np.radians(8.639)), 5028.0, float(np.interp(225.0, depth, speed)), 0.05
    vals_arcs, vals_cpp, vals_py = [], [], []
    for sig_val in (0.500, 0.919, 1.635):
        sig = [sig_val] * len(depth)
        vals_arcs.append(gs.core.live_profile_depth_sigma(own_z, el_rad, sr, depth, speed, sig, g_sig, 1000.0, True, True, c_rec))
        vals_cpp.append(gs.core.live_profile_depth_sigma(own_z, el_rad, sr, depth, speed, sig, g_sig, 1000.0, False, True, c_rec))
        vals_py.append(el_mod.profile_depth_sigma(own_z, el_rad, sr, depth, speed, sig, g_sig, 1000.0, nonlinear=True, sound_speed=c_rec))
    assert vals_arcs[0] <= vals_arcs[1] <= vals_arcs[2], vals_arcs
    assert vals_cpp[0] <= vals_cpp[1] <= vals_cpp[2], vals_cpp
    np.testing.assert_allclose(vals_cpp, vals_py, rtol=0, atol=1e-9)
