"""Rigid targets and shadows per eigenray pair (sonar-kvjc, findings 7 and 8; sim/perpath.py; on by default since the
owner's decision of 2026-12-04). Both simulator engines."""

import numpy as np
import pytest

from gpusonar.sim import engine as sim_engine
from gpusonar.sim import perpath
from gpusonar.sim.propagation import ImageSourceProvider, two_way_paths
from gpusonar.sim.scene import Scene, build_scene


def _engines():
    out = ["numpy"]
    try:
        sim_engine.resolve("cpp")
        out.append("cpp")
    except Exception:                                   # noqa: BLE001
        pass
    return out


ENGINES = _engines()
TX = np.array([0.0, 0.0, 6.0])
RX = np.array([0.0, 0.0, 6.0])


def _provider(engine):
    return ImageSourceProvider(1500.0, surface_z=0.0, bottom_z=30.0, bottom={"sediment": "medium_sand"}, max_order=1,
                               engine=engine)


def _mine_scene():
    item = {"type": "mesh", "label": "mine", "shape": "manta_mine", "origin": [60.0, 0.0, 29.5], "radius_bottom_m": 0.5,
            "radius_top_m": 0.38, "height_m": 0.5, "n_azimuth": 16, "reflection": 0.85, "max_edge_m": 0.3,
            "sbr_bounces": 1, "cast_shadow": False}
    return build_scene([item], np.random.default_rng(1))


def _run(scene, engine, aspect, shadows):
    prov = _provider(engine)
    pts, amps, vel = scene.evaluate(0.0, TX, RX, frequency=120.0e+3, sound_speed=1500.0)
    return perpath.per_path_two_way(prov, scene, 0.0, TX, RX, pts, amps, vel, scene.lambert, None, frequency=120.0e+3,
                                    sound_speed=1500.0, aspect=aspect, shadows=shadows, engine=engine, straight=amps)


def _by_delay(q, p, a):
    key = np.round(np.linalg.norm(q - TX, axis=1) + np.linalg.norm(p - RX, axis=1), 6)
    order = np.lexsort((np.abs(a), key))
    return key[order], a[order]


@pytest.mark.parametrize("engine", ENGINES)
def test_a_mesh_takes_its_own_aspect_on_the_bounce_pairs(engine):
    scene = _mine_scene()
    prov = _provider(engine)
    pts, amps, _vel = scene.evaluate(0.0, TX, RX, frequency=120.0e+3, sound_speed=1500.0)
    out, back = prov.eigenrays(TX, pts), prov.eigenrays(RX, pts)
    amp3 = perpath.pair_amplitudes(scene, 0.0, TX, RX, pts, amps, out, back, frequency=120.0e+3, sound_speed=1500.0,
                                   straight=amps)
    co, cb = perpath.leg_class(out), perpath.leg_class(back)
    direct = (co[:, :, None] <= 1) & (cb[:, None, :] <= 1)
    straight = np.broadcast_to(amps[:, None, None], amp3.shape)
    # the direct-direct pairs: the straight line's aspect (to rounding: the leg's end is the sensor itself)
    np.testing.assert_allclose(np.abs(amp3[direct]), np.abs(straight[direct]), rtol=1e-6, atol=1e-12 * np.abs(amps).max())
    # a pair with a surface leg: the mine seen from above the surface (the sensor's image), its own aspect
    surface = (co[:, :, None] == 2) & (cb[:, None, :] == 2)
    e_new, e_old = np.sum(np.abs(amp3[surface]) ** 2), np.sum(np.abs(straight[surface]) ** 2)
    assert abs(10.0 * np.log10(e_new / e_old)) > 0.5, (e_new, e_old)


def test_the_two_engines_give_the_same_per_path_pairs():
    if "cpp" not in ENGINES:
        pytest.skip("the C++ simulator is not in the loaded module")
    scene = _mine_scene()
    k0, a0 = _by_delay(*_run(scene, "numpy", True, True)[:3])
    k1, a1 = _by_delay(*_run(scene, "cpp", True, True)[:3])
    assert np.array_equal(k0, k1)
    np.testing.assert_allclose(np.abs(a1), np.abs(a0), rtol=1e-9)


def _point_behind_a_sphere(z_sphere):
    scene = Scene()
    scene.add_points([[80.0, 0.0, 15.0]], 1.0, label="target")
    scene.occluders.append(("sphere", (40.0, 0.0, z_sphere), 3.0))
    return scene


@pytest.mark.parametrize("engine", ENGINES)
def test_a_leg_hidden_on_the_straight_line_keeps_its_bounce_paths(engine):
    scene = _point_behind_a_sphere(10.5)             # on the straight line from 6 m to 15 m at x = 40 (z = 10.5)
    prov = _provider(engine)
    assert not scene.visible(TX, scene.positions)[0]
    q, p, a, _, _ = _run(scene, engine, aspect=False, shadows=True)
    assert len(a) > 0                                 # before: every path dropped
    lengths = np.linalg.norm(q - TX, axis=1)
    direct = np.linalg.norm(scene.positions[0] - TX)
    assert np.all(lengths > direct + 0.5)             # the direct legs are gone, the bounce legs stay
    _ = prov


@pytest.mark.parametrize("engine", ENGINES)
def test_a_target_seen_on_the_straight_line_loses_a_hidden_bounce_leg(engine):
    # the surface-bounce leg from 6 m to the surface and down to 15 m at 80 m passes x = 40 near z = 2.9 (its image
    # line from z = -15 to z = 6 is at z = -4.5 there, mirrored: 4.5); a sphere there hides that leg alone
    scene = _point_behind_a_sphere(4.5)
    assert scene.visible(TX, scene.positions)[0]
    prov = _provider(engine)
    q0, p0, a0, _, _ = two_way_paths(prov, TX, RX, scene.positions, scene.amplitudes, None, None, None, engine=engine)
    q1, p1, a1, _, _ = _run(scene, engine, aspect=False, shadows=True)
    assert 0 < len(a1) < len(a0)


@pytest.mark.parametrize("engine", ENGINES)
def test_without_rigid_targets_or_occluders_nothing_changes(engine):
    scene = Scene()
    scene.add_points([[80.0, 0.0, 15.0], [50.0, 3.0, 20.0]], 1.0, label="points")
    assert not perpath.applies(_provider(engine), scene)


def test_the_unfolded_leg_bounces_at_the_surface_where_the_image_says():
    prov = _provider("numpy")
    pt = np.array([[80.0, 0.0, 15.0]])
    es = prov.eigenrays(TX, pt)
    poly = perpath._end_on_points(perpath.unfolded_legs(es, TX, 0.0, 30.0), pt)
    j = int(np.flatnonzero((es.n_surface[0] == 1) & (es.n_bottom[0] == 0))[0])
    corners = poly[0, j]
    bounce = corners[np.argmin(corners[:, 2])]
    assert abs(bounce[2]) < 1e-9 and abs(bounce[0] - 80.0 * 6.0 / 21.0) < 1e-6   # x where the line to the image (-15 m) crosses 0
    assert np.allclose(corners[-1], pt[0])


@pytest.mark.parametrize("engine", ENGINES)
def test_a_scene_without_rigid_targets_or_occluders_is_the_same_with_the_keys_on_or_off(engine):
    from gpusonar.sim.simulator import run_scenario
    cfg = {"name": "pp", "sonar": "fls_120k", "fidelity": "image_source",
           "environment": {"name": "pp", "water_depth_m": 30.0, "bottom": "medium_sand", "wind_speed_m_s": 0.0,
                           "sound_speed_m_s": 1500.0},
           "platform": {"position": [0.0, 0.0, 6.0]}, "pings": {"count": 1},
           "propagation": {"max_order": 1},
           "scene": [{"type": "points", "positions": [[60.0, 0.0, 15.0]], "target_strength_db": 0.0}],
           "receiver": {"noise_rms": 0.0, "adc": False}, "seed": 1}
    base = run_scenario(cfg, engine=engine).records[0].samples.array
    off = run_scenario({**cfg, "synthesis": {"per_path_targets": False, "per_path_shadows": False}}, engine=engine).records[0].samples.array
    assert np.array_equal(base, off)                  # no rigid target, no occluder: the module is not used at all
