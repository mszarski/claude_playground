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


# --- synthesis.per_path_refracted (default true since sonar-rwcl; opt-in in D-382): the per-path treatment on the
# refracted tier, wired into simulate_ping ---------------------------------------------------------------------------

ISO_PROFILE = [1499.443, 1499.443, 1499.443, 1499.443]            # fls_120k_thermocline_mesh_iso's (uniform)
THERMOCLINE = [1512.0, 1512.3, 1497.3, 1497.0]                     # fls_120k_thermocline's
FACING_SURFACE_IMAGE = [-0.829, 0.0, -0.560]   # from (80, 0, 30) towards the sonar's surface image at z = -24 (ours)


def _refracted_cfg(tier, profile, scene, **synthesis):
    """A 60 m water column, the sonar at 24 m, one ping, no wind, no noise, no reverberation; `profile` None: the
    isovelocity speed of the uniform profile (for image_source)."""
    env = {"name": "pp", "water_depth_m": 60.0, "bottom": "medium_sand", "wind_speed_m_s": 0.0, "reference_depth_m": 24.0}
    if profile is None:
        env["sound_speed_m_s"] = ISO_PROFILE[0]
    else:
        env["profile"] = {"depth_m": [0.0, 18.0, 25.0, 60.0], "speed_m_s": list(profile)}
    return {"name": "pp", "sonar": "fls_120k_cross", "fidelity": tier,
            "sonar_overrides": {"receive": {"kind": "baseband", "sample_rate": 40.0e+3, "window": {"range": [60.0, 140.0]}}},
            "environment": env, "propagation": {"max_order": 1}, "platform": {"position": [0.0, 0.0, 24.0]},
            "pings": {"count": 1}, "scene": scene, "receiver": {"noise_rms": 0.0, "adc": False}, "seed": 1,
            "synthesis": synthesis}


def _plate(normal):
    return [{"type": "mesh", "label": "plate", "primitive": "plate", "lx": 2.0, "ly": 2.0, "normal": list(normal),
             "origin": [80.0, 0.0, 30.0], "reflection": 1.0, "max_edge_m": 0.25, "cast_shadow": False}]


def _record(cfg, engine):
    import warnings
    from gpusonar.sim.simulator import run_scenario
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # the scene's site notes; nothing here is about them
        return run_scenario(cfg, engine=engine).records[0].samples.array


def _db(a):
    return 10.0 * np.log10(np.sum(np.abs(a.astype(np.complex128)) ** 2))


OLD_DEFAULT_THERMOCLINE_DB = 2.9586   # the plate + point scene below, the code before sonar-rwcl (both engines, 2026-12-08)
OLD_GHOST_DB = -1.5978                # the ghost scene below, the code before sonar-rwcl (both engines, 2026-12-08)


@pytest.mark.parametrize("engine", ENGINES)
def test_per_path_refracted_is_the_default_and_false_gives_the_old_treatment(engine):
    """Default true since sonar-rwcl (the owner, 2026-12-08; before: default false, D-382): a refracted scene with a
    rigid target and an occluder gives the record of `per_path_refracted: true` when the key is absent, and
    `per_path_refracted: false` gives the tier's own earliest-path treatment of before, bit for bit (the record of
    `per_path_targets: false, per_path_shadows: false`, which is the branch the old default took), at the level the
    old default gave (pinned from the code before sonar-rwcl, both engines; bound 0.01 dB, ours). The key changes
    nothing on a straight tier (image_source)."""
    scene = _plate(FACING_SURFACE_IMAGE) + [{"type": "points", "positions": [[100.0, 5.0, 40.0]], "target_strength_db": 0.0}]
    scene[0]["cast_shadow"] = True
    absent = _record(_refracted_cfg("refracted", THERMOCLINE, scene), engine)
    true = _record(_refracted_cfg("refracted", THERMOCLINE, scene, per_path_refracted=True), engine)
    false = _record(_refracted_cfg("refracted", THERMOCLINE, scene, per_path_refracted=False), engine)
    old_branch = _record(_refracted_cfg("refracted", THERMOCLINE, scene, per_path_targets=False, per_path_shadows=False),
                         engine)
    assert np.array_equal(absent, true)
    assert np.array_equal(false, old_branch)
    assert not np.array_equal(absent, false)
    assert abs(_db(false) - OLD_DEFAULT_THERMOCLINE_DB) < 0.01, _db(false)
    img = _record(_refracted_cfg("image_source", None, scene), engine)
    img_off = _record(_refracted_cfg("image_source", None, scene, per_path_refracted=False), engine)
    assert np.array_equal(img, img_off)


@pytest.mark.parametrize("engine", ENGINES)
def test_per_path_refracted_mesh_aspect_matches_the_isovelocity_tier(engine):
    """A 2 m square plate (PO mesh, 120 kHz) at 80 m, 30 m deep, turned to face the sonar's surface image: the straight
    line misses its lobe, the surface-surface pair hits it. On a uniform profile the refracted tier with
    `per_path_refracted: true` gives the image_source tier's per-path echo (the virtual sensor of each leg is then the
    image itself): measured 0.0000 dB apart (bound 0.1 dB, ours), and the key moves the echo up as the per-path aspect
    does on image_source (measured +9.156 dB on both tiers; bound: more than +6 dB). Before the wiring the key was not
    read and on == off. Over the thermocline it moves the echo too (measured +2.521 dB; bound: more than +1 dB). The
    same numbers on the numpy and cpp engines (2026-12-08)."""
    plate = _plate(FACING_SURFACE_IMAGE)
    img_off = _db(_record(_refracted_cfg("image_source", None, plate, per_path_targets=False), engine))
    img_on = _db(_record(_refracted_cfg("image_source", None, plate), engine))
    iso_off = _db(_record(_refracted_cfg("refracted", ISO_PROFILE, plate, per_path_refracted=False), engine))
    iso_on = _db(_record(_refracted_cfg("refracted", ISO_PROFILE, plate), engine))          # the default since sonar-rwcl
    assert img_on - img_off > 6.0, (img_on, img_off)
    assert iso_on - iso_off > 6.0, (iso_on, iso_off)              # the same direction as the straight tier
    assert abs(iso_on - img_on) < 0.1, (iso_on, img_on)
    assert abs(iso_off - img_off) < 0.1, (iso_off, img_off)       # the tiers agree before the key too
    th_off = _db(_record(_refracted_cfg("refracted", THERMOCLINE, plate, per_path_refracted=False), engine))
    th_on = _db(_record(_refracted_cfg("refracted", THERMOCLINE, plate), engine))
    assert th_on - th_off > 1.0, (th_on, th_off)


@pytest.mark.parametrize("engine", ENGINES)
def test_per_path_refracted_shadow_keeps_the_bounce_legs(engine):
    """A point target behind a 3 m sphere on its direct line, uniform profile: the refracted tier's own shadow (the
    earliest curved path, the default) drops the target's every path; with `per_path_refracted: true` each leg is
    tested along its own curved polyline and the bounce pairs stay, as the image_source tier's per-path shadows keep
    them (to 0.1 dB, ours). Measured on both engines: off -101.26 dB (the sphere's own scatterers), on -22.33 dB,
    image_source -22.33 dB (0.0000 dB apart)."""
    scene = [{"type": "points", "positions": [[80.0, 0.0, 30.0]], "target_strength_db": 0.0},
             {"type": "sphere", "label": "blocker", "centre": [40.0, 0.0, 27.0], "radius": 3.0, "density": 0.2,
              "mu_db": -100.0}]                         # its own scatterers: 100 dB down, nothing to see
    off = _db(_record(_refracted_cfg("refracted", ISO_PROFILE, scene, per_path_refracted=False), engine))
    on = _db(_record(_refracted_cfg("refracted", ISO_PROFILE, scene), engine))              # the default since sonar-rwcl
    img = _db(_record(_refracted_cfg("image_source", None, scene), engine))
    assert on - off > 20.0, (on, off)                  # off: the target is gone (only the sphere's -100 dB is left)
    assert abs(on - img) < 0.1, (on, img)


# --- sonar-rwcl: the per-path treatment with synthesis.exact_ray_doppler and with target pose ticks ------------------
# Before, either switched the per-path aspect and shadows off (project audit 2026-12, item A2: a 2 m plate -60.55 dB
# against -41.22 dB), with a warning since the audit.

def _no_warnings_record(cfg, engine):
    """The record, and that no warning about the per-path treatment was given."""
    import warnings
    from gpusonar.sim.simulator import run_scenario
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rec = run_scenario(cfg, engine=engine).records[0].samples.array
    assert not [w for w in caught if "per-path" in str(w.message)], [str(w.message) for w in caught]
    return rec


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("tier,profile", [("image_source", None), ("refracted", THERMOCLINE)])
def test_exact_ray_doppler_keeps_the_per_path_aspect(engine, tier, profile):
    """The plate that faces the sonar's surface image, nothing moving: `exact_ray_doppler: true` gives the per-path
    record (bound 0.001 dB, ours; nothing moves, so the exact projection has nothing to project), and the per-path
    level is well above the straight-line one (more than +2 dB on the thermocline, +6 dB on image_source, as in
    test_per_path_refracted_mesh_aspect_matches_the_isovelocity_tier). Before sonar-rwcl `exact_ray_doppler` gave the
    straight-line record."""
    plate = _plate(FACING_SURFACE_IMAGE)
    per_path = _db(_record(_refracted_cfg(tier, profile, plate), engine))
    straight = _db(_record(_refracted_cfg(tier, profile, plate, per_path_targets=False), engine))
    exact = _db(_no_warnings_record(_refracted_cfg(tier, profile, plate, exact_ray_doppler=True), engine))
    assert abs(exact - per_path) < 1.0e-3, (exact, per_path)
    assert per_path - straight > (6.0 if tier == "image_source" else 1.0), (per_path, straight)


def _image(source, cls, bottom_z):
    """The source's image for a first-order leg class (perpath.leg_class: 0, 1 direct, 2 surface, 3 bottom)."""
    src = np.array(source, dtype=float)
    if cls == 2:
        src[2] = -src[2]
    elif cls == 3:
        src[2] = 2.0 * bottom_z - src[2]
    return src


@pytest.mark.parametrize("engine", ENGINES)
def test_exact_ray_doppler_gives_each_per_path_pair_its_own_leg_doppler(engine):
    """A moving mine (rigid: its pairs go through per-path pieces, one pairing call per ray pair) on the image_source
    tier with `exact_ray_doppler`: each kept pair's two-way path-length rate, read from the kernel's inputs as
    vq . (q - tx) / |q - tx| + vp . (p - rx) / |p - rx|, equals the analytic rate of its two straight unfolded legs,
    v . (x - image_out) / |x - image_out| + v . (x - image_back) / |x - image_back| (each image of the projector or array
    for the leg's class: itself, mirrored in z = 0, or in z = 30 m), to 1e-9 m/s (ours). The Doppler shift is
    -f0 / c times that rate. Without the exact projection a surface leg carries the raw velocity, whose rate differs."""
    scene = _mine_scene()
    prov = _provider(engine)
    pts, amps, _vel = scene.evaluate(0.0, TX, RX, frequency=120.0e+3, sound_speed=1500.0)
    v = np.array([1.5, -0.4, 0.8])
    vel = np.tile(v, (len(pts), 1))
    q, p, a, vq, vp, (pt, jo, jb), out, back = perpath.per_path_two_way(
        prov, scene, 0.0, TX, RX, pts, amps, vel, scene.lambert, None, frequency=120.0e+3, sound_speed=1500.0,
        aspect=True, shadows=True, engine=engine, straight=amps, exact_ray_doppler=True, with_rows=True)
    assert len(a) == len(pt) > 0
    co, cb = perpath.leg_class(out), perpath.leg_class(back)
    assert set(np.unique(co[pt, jo])) >= {0, 2, 3}          # direct, surface and bottom legs all present
    rate = np.zeros(len(a))
    analytic = np.zeros(len(a))
    for i in range(len(a)):
        x = pts[pt[i]]
        for src, end, vel_end, cls in ((TX, q[i], vq[i], co[pt[i], jo[i]]), (RX, p[i], vp[i], cb[pt[i], jb[i]])):
            img = _image(src, cls, 30.0)
            d = x - img
            assert abs(np.linalg.norm(end - src) - np.linalg.norm(d)) < 1e-6          # the pair's leg is that image's
            rate[i] += vel_end @ (end - src) / np.linalg.norm(end - src)
            analytic[i] += v @ d / np.linalg.norm(d)
    np.testing.assert_allclose(rate, analytic, rtol=0.0, atol=1e-9)
    doppler_hz = -120.0e+3 / 1500.0 * rate
    assert np.ptp(doppler_hz) > 10.0                     # the pairs do differ (a direct and a bottom-bottom pair)
    _q, _p, _a, vq0, _vp0 = perpath.per_path_two_way(
        prov, scene, 0.0, TX, RX, pts, amps, vel, scene.lambert, None, frequency=120.0e+3, sound_speed=1500.0,
        aspect=True, shadows=True, engine=engine, straight=amps)
    raw_rate = np.einsum("ij,ij->i", vq0, (_q - TX) / np.linalg.norm(_q - TX, axis=1, keepdims=True))
    surf = co[pt, jo] == 2
    assert np.abs(raw_rate[surf] - np.einsum("ij,ij->i", vq[surf], (q[surf] - TX) / np.linalg.norm(q[surf] - TX, axis=1, keepdims=True))).max() > 0.1


def _ticks_cfg(scene, idx, position, velocity, **synthesis):
    cfg = _refracted_cfg("image_source", None, scene, **synthesis)
    t = [-1.0, 0.0, 1.0, 2.0]
    cfg["target_pose_ticks"] = {idx: [{"t": tk, "position": list(np.asarray(position) + np.asarray(velocity) * tk),
                                      "velocity": list(velocity)} for tk in t]}
    return cfg


def _n_scatterers(items):
    return len(build_scene(items, np.random.default_rng(1)))


@pytest.mark.parametrize("engine", ENGINES)
def test_target_pose_ticks_keep_the_per_path_aspect(engine):
    """The plate and a point target with pose ticks that hold it still where the scene puts it: the per-path record
    (bound 0.001 dB, ours), well above the straight-line one. Before sonar-rwcl the ticks gave the straight-line
    record."""
    point = [80.0, 4.0, 35.0]
    scene = _plate(FACING_SURFACE_IMAGE) + [{"type": "points", "positions": [point], "target_strength_db": -20.0}]
    idx = _n_scatterers(_plate(FACING_SURFACE_IMAGE))
    plain = _db(_record(_refracted_cfg("image_source", None, scene), engine))
    straight = _db(_record(_refracted_cfg("image_source", None, scene, per_path_targets=False), engine))
    ticked = _db(_no_warnings_record(_ticks_cfg(scene, idx, point, [0.0, 0.0, 0.0]), engine))
    assert abs(ticked - plain) < 1.0e-3, (ticked, plain)
    assert plain - straight > 6.0, (plain, straight)


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("engine", ENGINES)
def test_a_moving_ticked_point_beside_a_rigid_target_is_the_ticked_point_alone_plus_the_target(engine, exact):
    """A point target with pose ticks at 3 m/s beside the plate: its pairs go through the per-path pieces (the plate
    makes the pair amplitudes non-uniform), so its hit time and acceleration are carried onto each pair by the pair's
    indices. The record is the sum of the plate's record and the moving point's record alone (which takes the
    non-per-path pose-tick branch of D-377, no rigid target), to 1e-5 of the record's peak (ours; float32 samples);
    with and without `exact_ray_doppler`."""
    point = [80.0, 4.0, 35.0]
    v = [-3.0, 1.0, 0.5]
    plate = _plate(FACING_SURFACE_IMAGE)
    pnt = [{"type": "points", "positions": [point], "target_strength_db": 0.0}]
    idx = _n_scatterers(plate)
    both = _no_warnings_record(_ticks_cfg(plate + pnt, idx, point, v, exact_ray_doppler=exact), engine)
    alone = _record(_ticks_cfg(pnt, 0, point, v, exact_ray_doppler=exact), engine)
    plate_only = _record(_refracted_cfg("image_source", None, plate, exact_ray_doppler=exact), engine)
    still = _record(_ticks_cfg(pnt, 0, point, [0.0, 0.0, 0.0], exact_ray_doppler=exact), engine)
    assert not np.allclose(alone, still)                 # the motion does change the point's echo
    total = plate_only.astype(np.complex128) + alone.astype(np.complex128)
    peak = np.abs(total).max()
    assert np.abs(both.astype(np.complex128) - total).max() < 1.0e-5 * peak


def _ghost_cfg(**synthesis):
    """Two pings 0.06 s apart, the plate at 80 m beyond the 20 to 65 m window: its own echo falls after the window, the
    first ping's echo lands in the second ping's window as a cross-ping ghost (direct pair at about 35 m)."""
    cfg = _refracted_cfg("image_source", None, _plate(FACING_SURFACE_IMAGE), **synthesis)
    cfg["sonar_overrides"] = {"receive": {"kind": "baseband", "sample_rate": 40.0e+3, "window": {"range": [20.0, 65.0]}}}
    cfg["pings"] = {"count": 2, "interval": 0.06,
                    "cross_ping": {"enabled": True, "lookback_pings": 1, "echoes": True, "reverberation": False}}
    return cfg


def _ghost_records(cfg, engine):
    import warnings
    from gpusonar.sim.simulator import run_scenario
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [r.samples.array for r in run_scenario(cfg, engine=engine).records]


@pytest.mark.parametrize("engine", ENGINES)
def test_cross_ping_ghosts_take_the_per_path_aspect(engine):
    """sonar-rwcl: a cross-ping ghost's rigid target takes the per-path aspect under the ping's own keys, as the
    ping's own echo does: the plate facing the sonar's surface image, seen only as the first ping's ghost in the
    second ping's window, moves up by more than 6 dB against `per_path_targets: false` (the plate's own echo moves
    +9.156 dB in the same geometry). Before, a ghost kept the straight-line aspect whatever the keys; with the keys
    false the ghost record is that of before (pinned from the code before sonar-rwcl, 0.01 dB, ours)."""
    on = _ghost_records(_ghost_cfg(), engine)
    off = _ghost_records(_ghost_cfg(per_path_targets=False, per_path_shadows=False), engine)
    assert np.abs(on[0]).max() == 0.0 and np.abs(on[1]).max() > 0.0   # only the second ping holds an echo: the ghost
    assert _db(on[1]) - _db(off[1]) > 6.0, (_db(on[1]), _db(off[1]))
    assert abs(_db(off[1]) - OLD_GHOST_DB) < 0.01, _db(off[1])
