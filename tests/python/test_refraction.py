"""sonar-xp9i phase 1: the `refracted` tier (sim/refraction.py), curved paths through a depth-only profile.

Oracles: closed forms (constant-gradient arcs, a two-layer Snell path by Fermat's principle), the image-source tier in
isovelocity water, the independent fan-shooting code (python/gpusonar/raytrace.py), and Bellhop run as a separate
program (skips without GPUSONAR_BELLHOP; fails under GPUSONAR_REQUIRE_ORACLES=1). Tolerances were set from the
measured worst case with the margin stated beside each. Every test that solves runs on both simulator engines (the
`engine` fixture; phase 2 ported the solver to C++, libs/sim refraction.cpp); the closed forms' own tests
(`layer_terms`, `channel`) are NumPy's, the C++ ones are held to them through `solve` (test_refraction_cpp.py)."""


import numpy as np
import pytest

from gpusonar import raytrace
from gpusonar.sim import engine as sim_engine
from gpusonar.sim import refraction as rf
from gpusonar.sim.propagation import ImageSourceProvider, make_provider

THERMO_Z = [0.0, 18.0, 25.0, 60.0]                  # the illustrative thermocline of the scenes (ours)
THERMO_C = [1512.0, 1512.3, 1497.3, 1497.0]
BOTTOM = {"speed": 1650.0, "density": 1.9, "attenuation": 0.8}


@pytest.fixture(params=["numpy", "cpp"])
def engine(request):
    """Both simulator engines (sonar-xp9i phase 2): the C++ one needs a module with the tier's bindings."""
    if request.param == "cpp" and not (sim_engine.HAVE_CPP and hasattr(sim_engine.core, "sim_refracted_solve")):
        pytest.skip("the C++ simulator engine with the refracted tier is not in this module")
    return request.param


def _points(n=400, seed=3):
    rng = np.random.default_rng(seed)
    pts = np.column_stack([rng.uniform(5.0, 300.0, n), rng.uniform(-150.0, 150.0, n), rng.uniform(0.0, 60.0, n)])
    pts[:4, 2] = 20.0                               # at the source's depth
    pts[4:7, 2] = 0.0                               # on the surface
    pts[7:10, 2] = 60.0                             # on the bed
    return pts


# --- closed forms ------------------------------------------------------------------------------------------------

def test_constant_gradient_travel_time_is_the_hyperbolic_distance(engine):
    """c = c0 + g z: rays are circles and the travel time between two points is acosh(1 + g^2 rho^2 / (2 c1 c2)) / g
    (rho the straight distance; PHYSICS_NOTES 47.2, ours), for paths that turn and paths that do not.
    Measured worst 2.7e-11 s (a point at the source's depth, moved 1 um on its direct family: PHYSICS_NOTES 47.3); tolerance 1e-10 s."""
    g, c0 = 0.5, 1500.0
    prof = rf.LayeredProfile([0.0, 400.0], [c0, c0 + g * 400.0], 400.0)
    zs = 50.0
    zt = np.array([30.0, 50.0, 80.0, 120.0, 10.0, 49.0])
    r = np.array([100.0, 250.0, 300.0, 150.0, 290.0, 40.0])
    sol = rf.solve_on(engine, prof, zs, zt, r, max_order=0, max_turns=1)
    direct = sol["turns"] <= 1
    k = sol["point"][direct]
    assert sorted(set(k)) == list(range(len(zt)))
    c1, c2 = c0 + g * zs, c0 + g * zt[k]
    t_cf = np.arccosh(1.0 + g * g * (r[k] ** 2 + (zt[k] - zs) ** 2) / (2.0 * c1 * c2)) / g
    assert np.max(np.abs(sol["t"][direct] - t_cf)) < 1e-10


def test_constant_gradient_turning_depth_and_range():
    """A ray launched at grazing angle a in c = c0 + g z is a circle of radius 1 / (p g): it turns at the depth where
    c = c_s / cos a, a horizontal distance sin(a) / (p g) away (ours, the circle's geometry)."""
    g, c0, zs = 0.8, 1490.0, 100.0
    prof = rf.LayeredProfile([0.0, 1000.0], [c0, c0 + g * 1000.0], 1000.0)
    a = np.radians([0.5, 2.0, 5.0, 12.0])
    c_s = c0 + g * zs
    ray = rf.make_ray(a, c_s)
    top, bot, top_turn, bot_turn = rf.channel(prof, ray, zs, a)
    assert np.all(bot_turn) and not np.any(top_turn & (top > 0.0) & (np.degrees(a) > 20))
    z_turn = (c_s / np.cos(a) - c0) / g
    assert np.max(np.abs(bot - z_turn)) < 1e-9
    x_turn = rf.leg_terms(prof, ray, np.full(a.shape, zs), bot, turn2=bot_turn)[0]
    assert np.max(np.abs(x_turn - np.sin(a) / (ray[0] * g))) < 1e-9
    # the full cycle down and back: the family (down, one turn) reaches zs again at twice that distance
    ft = rf.family_terms(prof, zs, a, 1, 1, np.full(a.shape, zs))
    assert np.max(np.abs(ft["x"] - 2.0 * np.sin(a) / (ray[0] * g))) < 1e-8
    assert np.all(ft["turns"] == 1) and np.all(ft["n_bottom"] == 0)


def test_layer_terms_straight_limit_and_textbook_forms():
    """With no gradient the layer formulas are dz cot(a), dz / (c sin a), dz / sin a exactly (to rounding: measured
    2.2e-16); with a gradient they equal the textbook arc forms (s_a - s_b) / (p g), ln(c_b (1 + s_a) / (c_a (1 + s_b))) / g
    and (asin(p c_b) - asin(p c_a)) / (p g), which divide by g (measured 1e-12 relative at g = 0.1 / s; tolerance 1e-9)."""
    c, dz = 1500.0, 7.0
    a = np.radians([0.01, 1.0, 10.0, 60.0])
    ray = rf.make_ray(a, c)
    x, t, length = rf.layer_terms(ray, 0.0, dz, c, c)
    for got, want in ((x, dz / np.tan(a)), (t, dz / (c * np.sin(a))), (length, dz / np.sin(a))):
        assert np.max(np.abs(got / want - 1.0)) < 1e-14
    a = np.radians([2.0, 10.0, 60.0])
    for g in (0.1, -0.1):
        ray = rf.make_ray(a, c)
        p = ray[0]
        cb = c + g * dz
        sa, sb = np.sqrt(1 - (p * c) ** 2), np.sqrt(1 - (p * cb) ** 2)
        x, t, length = rf.layer_terms(ray, 0.0, dz, c, cb)
        assert np.allclose(x, (sa - sb) / (p * g), rtol=1e-9, atol=0.0)
        assert np.allclose(t, np.log(cb * (1 + sa) / (c * (1 + sb))) / g, rtol=1e-9, atol=0.0)
        assert np.allclose(length, (np.arcsin(p * cb) - np.arcsin(p * c)) / (p * g), rtol=1e-9, atol=0.0)


def test_two_layer_snell_path_is_fermats(engine):
    """Two isovelocity layers (a sharp step at 20 m, approximated by a 1 mm ramp): the direct path from 10 m to 45 m at
    150 m is the least-time path through the interface (Fermat: minimise over the crossing point). Measured
    difference 1.3e-8 s, from the ramp; tolerance 1e-7 s."""
    c1, c2, zi = 1500.0, 1480.0, 20.0
    prof = rf.LayeredProfile([0.0, zi, zi + 1e-3, 100.0], [c1, c1, c2, c2], 100.0)
    zs, zt, r = 10.0, 45.0, 150.0
    sol = rf.solve_on(engine, prof, zs, np.array([zt]), np.array([r]), max_order=0)
    xs = np.linspace(0.0, r, 200001)
    t_all = np.hypot(xs, zi - zs) / c1 + np.hypot(r - xs, zt - zi) / c2
    i = int(np.argmin(t_all))
    assert sol["t"][0] == pytest.approx(t_all[i], abs=1e-7)
    # Snell: cos(a) / c is the same on both sides
    cos1 = xs[i] / np.hypot(xs[i], zi - zs)
    cos2 = (r - xs[i]) / np.hypot(r - xs[i], zt - zi)
    assert cos1 / c1 == pytest.approx(cos2 / c2, rel=1e-4)
    assert np.cos(sol["a"][0]) / c1 == pytest.approx(cos1 / c1, rel=1e-4)


# --- isovelocity equals today ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("bottom", [{"sediment": "medium_sand"}, {"sediment": "rock"},
                                    {"speed": 1700.0, "density": 1.8, "attenuation": 0.5,
                                     "layers": [{"thickness_m": 0.4, "speed": 1560.0, "density": 1.5, "attenuation": 0.2}]}])
def test_isovelocity_equals_image_source(bottom, engine):
    """A constant profile gives the image-source tier's eigenrays: same paths and bounce counts, delays within 1e-11 s
    (measured 1.1e-12 s; 9x margin), amplitudes (fluid, elastic, layered bottoms) within 2e-5 relative (measured
    5.2e-6, the central difference for dX/da; 4x), launch and arrival directions within 1e-7 (measured 1.0e-8; 10x)."""
    pts = _points()
    src = np.array([0.0, 0.0, 20.0])
    kw = dict(bottom_z=60.0, bottom=dict(bottom), max_order=1, frequency=120.0e3)
    iso = ImageSourceProvider(1500.0, engine=engine, **kw)
    ref = rf.RefractedProvider(1500.0, {"depth": [0.0, 60.0], "speed": [1500.0, 1500.0]}, engine=engine, **kw)
    a, b = iso.eigenrays(src, pts), ref.eigenrays(src, pts)
    assert a.valid.sum() == b.valid.sum()
    worst = np.zeros(3)
    for i in range(len(pts)):
        for j in np.flatnonzero(a.valid[i]):
            k = [k for k in np.flatnonzero(b.valid[i]) if b.n_surface[i, k] == a.n_surface[i, j] and b.n_bottom[i, k] == a.n_bottom[i, j]
                 and abs(b.delay[i, k] - a.delay[i, j]) < 1e-6]
            assert len(k) == 1, (i, j)
            k = k[0]
            worst = np.maximum(worst, [abs(b.delay[i, k] - a.delay[i, j]), abs(b.amplitude[i, k] - a.amplitude[i, j]) / abs(a.amplitude[i, j]),
                                       max(np.abs(b.launch[i, k] - a.launch[i, j]).max(), np.abs(b.arrival[i, k] - a.arrival[i, j]).max())])
    assert worst[0] < 1e-11 and worst[1] < 2e-5 and worst[2] < 1e-7, worst


def test_isovelocity_order_follows_the_image_source_energy_rule(engine):
    """Without max_order the bounce order is the image-source tier's energy rule on the same boundaries."""
    kw = dict(bottom_z=30.0, bottom={"sediment": "rock"})
    iso = ImageSourceProvider(1500.0, engine=engine, **kw)
    ref = rf.RefractedProvider(1500.0, {"depth": [0.0, 30.0], "speed": [1500.0, 1500.0]}, engine=engine, **kw)
    pts = np.array([[200.0, 0.0, 12.0], [80.0, 10.0, 25.0]])
    a, b = iso.eigenrays([0.0, 0.0, 10.0], pts), ref.eigenrays([0.0, 0.0, 10.0], pts)
    assert ref.order_used == iso.order_used >= 2
    assert a.valid.sum() == b.valid.sum()


# --- the independent fan-shooting code -----------------------------------------------------------------------------

def test_thermocline_agrees_with_the_fan_shooting_code(engine):
    """python/gpusonar/raytrace.py (fan of launch angles, bisection; its own stepping code, held to libs/live) finds
    the same paths through the thermocline, with delays within 1e-10 s (measured 1.5e-12 s) and spreading within
    0.2 dB (measured 0.034 dB; the fan's amplitude comes from its two bracketing rays, ours from a derivative on the
    closed form)."""
    zz, cc = THERMO_Z, THERMO_C
    prof, fan_prof = rf.LayeredProfile(zz, cc, 60.0), raytrace.Profile(zz, cc, 60.0)
    worst_t, worst_db, n = 0.0, 0.0, 0
    for zs, zt, r in ((10.0, 40.0, 150.0), (10.0, 40.0, 290.0), (10.0, 12.0, 250.0), (20.0, 50.0, 100.0),
                      (30.0, 5.0, 200.0), (10.0, 10.0, 300.0)):
        fan = raytrace.eigenrays(fan_prof, zs, zt, r, max_bounces=1, bottom=None)
        sol = rf.solve_on(engine, prof, zs, np.array([zt]), np.array([r]), max_order=1)
        mine = [k for k in range(len(sol["t"])) if sol["n_bottom"][k] == 0]
        assert len(mine) == len(fan), (zs, zt, r)
        for e in fan:
            k = min(mine, key=lambda k: abs(sol["t"][k] - e.time))
            assert (sol["n_surface"][k], sol["turns"][k]) == (e.n_surface, e.turns)
            worst_t = max(worst_t, abs(sol["t"][k] - e.time))
            worst_db = max(worst_db, abs(20.0 * np.log10(sol["amplitude"][k] / abs(e.amplitude))))
            n += 1
    assert n >= 12 and worst_t < 1e-10 and worst_db < 0.2, (worst_t, worst_db)


def test_paths_along_the_ray_end_where_they_should(engine):
    """`ray_points` walks each eigenray: it starts at the source, ends at the point, and its depths agree with the fan
    code's trace of the same launch angle (within 1 mm; measured 2e-7 m)."""
    prof, fan_prof = rf.LayeredProfile(THERMO_Z, THERMO_C, 60.0), raytrace.Profile(THERMO_Z, THERMO_C, 60.0)
    zt, r = np.array([40.0, 10.0, 5.0]), np.array([150.0, 300.0, 200.0])
    sol = rf.solve_on(engine, prof, 10.0, zt, r, max_order=1)
    pts = rf.ray_points_on(engine, prof, 10.0, np.abs(sol["a"]), sol["family_d0"], sol["family_m"], zt[sol["point"]], r[sol["point"]], 12)
    worst = 0.0
    for i in range(len(sol["t"])):
        for j in (3, 6, 9):
            fan = raytrace.trace(fan_prof, 10.0, float(sol["a"][i]), float(pts[i, j, 0]))
            worst = max(worst, abs(fan.z - pts[i, j, 1]))
    assert worst < 1e-3, worst


# --- the provider in the simulator's terms ----------------------------------------------------------------------------

def test_cpp_engine_runs_the_tier(engine):
    """Phase 1 refused the tier on the C++ engine (this test then checked the refusal); since phase 2 both engines run
    it. A C++ engine on a module without the tier's bindings still refuses with the engine error, never runs NumPy."""
    prov = make_provider("refracted", 1500.0, {"profile": {"depth": THERMO_Z, "speed": THERMO_C}, "bottom_z": 60.0,
                                               "bottom": BOTTOM}, engine=engine)
    es = prov.eigenrays([0.0, 0.0, 10.0], [[100.0, 0.0, 30.0]])
    assert es.valid.any()
    assert issubclass(rf.RefractedEngineUnavailable, sim_engine.EngineUnavailable)


def test_walls_and_slopes_are_refused_not_ignored():
    for extra in ({"walls": [{"axis": 1, "position": 20.0, "coefficient": 0.7}]}, {"bottom_slope": [0.0, 0.1]}):
        with pytest.raises(ValueError, match="not carried over"):
            rf.RefractedProvider(1500.0, {"depth": THERMO_Z, "speed": THERMO_C}, bottom_z=60.0, bottom=BOTTOM, **extra)


def test_boundary_angles_are_the_curved_rays(engine):
    """Surface and bottom bounces take their grazing angle where the curved ray meets the boundary, arccos(p c) there,
    and the bottom coefficient is the Rayleigh one at that angle (not at the straight line's, nor the launch angle)."""
    prov = rf.RefractedProvider(1512.17, {"depth": THERMO_Z, "speed": THERMO_C}, bottom_z=60.0, bottom=BOTTOM, max_order=1,
                                engine=engine)
    from gpusonar.sim.propagation import rayleigh_reflection
    es = prov.eigenrays([0.0, 0.0, 10.0], [[120.0, 0.0, 40.0]])
    sol = prov.last
    for k in range(es.n_rays):
        if not es.valid[0, k]:
            continue
        i = int(np.flatnonzero(np.isclose(sol["t"], es.delay[0, k]))[0])
        if es.n_bottom[0, k]:
            g_b = np.arccos(sol["p"][i] * THERMO_C[-1])
            assert es.bottom_grazing[0, k] == pytest.approx(g_b)
            r_b = rayleigh_reflection(g_b, THERMO_C[-1], **BOTTOM)
            assert es.amplitude[0, k] == pytest.approx(sol["amplitude"][i] * r_b, rel=1e-9)
            launch = abs(np.arcsin(es.launch[0, k, 2]))
            assert abs(g_b - launch) > np.radians(0.3)          # it is not the launch angle in this water
        if es.n_surface[0, k]:
            assert es.surface_grazing[0, k] == pytest.approx(np.arccos(sol["p"][i] * THERMO_C[0]))


def test_absorption_follows_the_arc(engine):
    """The kernel applies absorption over c * delay; the provider multiplies by the difference to the absorption
    integrated along the arc: none in isovelocity water with a depth-free model (Thorp), and
    10^(-alpha (l - c t) / 20) in the thermocline."""
    from gpusonar import acoustics
    pts = _points(50)
    absorption = {"model": "thorp", "water": [10.0, 35.0, 0.0, 8.0], "frequency": 120.0e3}
    kw = dict(bottom_z=60.0, bottom=BOTTOM, max_order=1, engine=engine)
    flat = rf.RefractedProvider(1500.0, {"depth": [0.0, 60.0], "speed": [1500.0, 1500.0]}, **kw)
    flat_abs = rf.RefractedProvider(1500.0, {"depth": [0.0, 60.0], "speed": [1500.0, 1500.0]}, absorption=absorption, **kw)
    a, b = flat.eigenrays([0, 0, 20.0], pts), flat_abs.eigenrays([0, 0, 20.0], pts)
    # measured 3.1e-9 (a point at the source's depth, moved 1 um); tolerance 3e-8
    assert np.allclose(a.amplitude, b.amplitude, rtol=3e-8, atol=0.0)
    th = rf.RefractedProvider(1512.17, {"depth": THERMO_Z, "speed": THERMO_C}, absorption=absorption, **kw)
    th0 = rf.RefractedProvider(1512.17, {"depth": THERMO_Z, "speed": THERMO_C}, **kw)
    c, d = th.eigenrays([0, 0, 10.0], pts), th0.eigenrays([0, 0, 10.0], pts)
    alpha = float(acoustics.absorption(120.0e3, 10.0, 35.0, 0.0, 8.0, "thorp"))
    ok = d.valid
    expect = 10.0 ** (-alpha * (d.path_length - 1512.17 * d.delay) / 20.0)
    assert np.allclose(np.abs(c.amplitude[ok]) / np.abs(d.amplitude[ok]), expect[ok], rtol=1e-9)


def test_caustic_phase_and_clip(engine):
    """Rays that have passed one caustic carry +j (the -pi/2 of exp(-i omega t), conjugated), and the spreading at a
    caustic is clipped at caustic_clip times spherical; neither happens in isovelocity water, nor in a constant
    gradient (circular rays from a point form no caustic in the water).

    Changed in phase 2: phase 1 used the surface duct of a constant gradient as its caustic case and asserted that its
    turning rays carry +j; that was the sign rule's error (it undid a turning point like a reflection), and Bellhop
    puts no phase on those arrivals (test_bellhop_caustic_phase below). The caustic case is now the thermocline
    seen from 24 m, where Bellhop agrees on the +j (three arrivals)."""
    prov = rf.RefractedProvider(1500.0, {"depth": [0.0, 60.0], "speed": [1500.0, 1500.0]}, bottom_z=60.0, bottom=BOTTOM,
                                max_order=2, engine=engine)
    prov.eigenrays([0, 0, 20.0], _points(100))
    assert not np.any(prov.last["kmah"]) and not np.any(prov.last["caustic"])
    duct = rf.RefractedProvider(1500.0, {"depth": [0.0, 60.0], "speed": [1500.0, 1503.0]}, bottom_z=60.0, bottom=BOTTOM,
                                max_order=0, max_turns=3, engine=engine)
    r = np.linspace(200.0, 2000.0, 40)
    duct.eigenrays([0, 0, 10.0], np.column_stack([r, np.zeros_like(r), np.full_like(r, 10.0)]))
    assert duct.last["turns"].max() >= 1 and not np.any(duct.last["kmah"])
    th = rf.RefractedProvider(1500.0, {"depth": THERMO_Z, "speed": THERMO_C}, bottom_z=60.0, bottom=BOTTOM,
                              max_order=0, max_turns=6, engine=engine)
    rr, zz = np.meshgrid(np.arange(50.0, 301.0, 10.0), [10.0, 24.0, 40.0])
    pts = np.column_stack([rr.ravel(), np.zeros(rr.size), zz.ravel()])
    es = th.eigenrays([0, 0, 24.0], pts)
    sol = th.last
    turned = np.flatnonzero(sol["kmah"] == 1)
    assert len(turned) >= 3
    for k in turned:
        i = sol["point"][k]
        j = int(np.flatnonzero(np.isclose(es.delay[i], sol["t"][k], rtol=0.0, atol=1e-12))[0])
        assert es.amplitude[i, j] == pytest.approx(1j * sol["amplitude"][k] * (-1.0) ** sol["n_surface"][k])
    slant = np.hypot(r[duct.last["point"]], 0.0)
    assert np.all(duct.last["amplitude"] <= 10.0 / slant * (1 + 1e-12))


# --- Bellhop -------------------------------------------------------------------------------------------------------

def _bellhop_or_skip():
    from gpusonar.sim.bellhop import find_bellhop
    exe = find_bellhop()          # the variable, the built-in program of the CMake build (sonar-vuey), or PATH
    if exe is None:
        pytest.skip("needs Bellhop: set GPUSONAR_BELLHOP to bellhop.exe")
    return exe


@pytest.mark.parametrize("frequency", [120.0e3, 330.0e3])
def test_bellhop_arrivals_at_the_scenes_frequencies(frequency, engine):
    """Bellhop (a separate GPL-3 process) on the thermocline at the FLS sonars' frequencies, receivers at grid nodes
    (no interpolation): every arrival we find with Bellhop's bounce counts lies within a fraction of a wavelength of
    one of Bellhop's (its own delay interpolation along its beams). Measured on this grid: 120 kHz median 0.029, max
    0.15 wavelengths, direct amplitudes' 95th percentile 0.04 dB; 330 kHz median 0.079, max 0.41 wavelengths, 0.05 dB.
    Tolerances: median 0.1 wavelength (1.3x at 330 kHz), max 1 wavelength (2.5x), amplitude 0.5 dB (10x)."""
    exe = _bellhop_or_skip()
    from gpusonar.sim.bellhop import OceanEnvironment, run_bellhop
    env = OceanEnvironment(depth=60.0, ssp_depth=np.array(THERMO_Z), ssp_speed=np.array(THERMO_C), bottom_speed=BOTTOM["speed"],
                           bottom_density=BOTTOM["density"], bottom_attenuation=BOTTOM["attenuation"])
    zs = 10.0
    depths, ranges = np.arange(2.5, 60.0, 7.5), np.arange(30.0, 301.0, 30.0)
    arr = run_bellhop(env, frequency, zs, depths, ranges, executable=exe)
    prof = rf.LayeredProfile(THERMO_Z, THERMO_C, 60.0)
    lam = 1500.0 / frequency
    err, amp_db = [], []
    for iz, z in enumerate(depths):
        sol = rf.solve_on(engine, prof, zs, np.full(len(ranges), z), ranges, 1)
        for k in range(len(sol["t"])):
            ir = sol["point"][k]
            same = np.flatnonzero((arr.n_surface[iz][ir] == sol["n_surface"][k]) & (arr.n_bottom[iz][ir] == sol["n_bottom"][k]))
            if not len(same):
                continue
            j = same[np.argmin(np.abs(arr.delay[iz][ir][same] - sol["t"][k]))]
            err.append(abs(arr.delay[iz][ir][j] - sol["t"][k]) * 1500.0 / lam)
            if sol["n_surface"][k] == 0 and sol["n_bottom"][k] == 0 and not sol["caustic"][k]:
                amp_db.append(20.0 * np.log10(abs(arr.amplitude[iz][ir][j]) / sol["amplitude"][k]))
    err = np.asarray(err)
    assert len(err) > 100
    assert np.median(err) < 0.1 and err.max() < 1.0, (np.median(err), err.max())
    assert np.percentile(np.abs(amp_db), 95) < 0.5


@pytest.mark.parametrize("zt", [24.0, 22.0])
def test_bellhop_shadow_boundary_matches(zt, engine):
    """A sonar at 24 m, in the base of the thermocline: rays launched upwards turn in it and come back down, rays
    steeper than the limiting one pass into the mixed layer and go to the surface, so beyond the longest return
    there is no direct path at the sonar's depth (the scenes' shadow zone). The last range with a direct arrival is
    the same in Bellhop as ours: measured 183 m and 166 m in both on a 1 m receiver spacing (zt 24 and 22 m);
    tolerance 2 m on a 1 m spacing."""
    exe = _bellhop_or_skip()
    from gpusonar.sim.bellhop import OceanEnvironment, run_bellhop
    env = OceanEnvironment(depth=60.0, ssp_depth=np.array(THERMO_Z), ssp_speed=np.array(THERMO_C), bottom_speed=BOTTOM["speed"],
                           bottom_density=BOTTOM["density"], bottom_attenuation=BOTTOM["attenuation"])
    zs = 24.0
    ranges = np.arange(100.0, 300.0, 1.0)
    arr = run_bellhop(env, 120.0e3, zs, [zt], ranges, executable=exe)
    prof = rf.LayeredProfile(THERMO_Z, THERMO_C, 60.0)
    sol = rf.solve_on(engine, prof, zs, np.full(len(ranges), zt), ranges, 0, max_turns=2)
    ours = np.zeros(len(ranges), dtype=bool)
    ours[sol["point"]] = True
    theirs = np.array([np.any((arr.n_surface[0][i] == 0) & (arr.n_bottom[0][i] == 0)) for i in range(len(ranges))])
    assert ours[0] and not ours[-1], "the geometry must cross the shadow boundary"
    last_ours, last_theirs = ranges[ours][-1], ranges[theirs][-1]
    assert np.all(ours[ranges <= last_ours])                     # lit up to the boundary, no gap
    assert abs(last_ours - last_theirs) <= 2.0, (last_ours, last_theirs)


@pytest.mark.parametrize("case", ["duct", "thermocline"])
def test_bellhop_caustic_phase(case, engine):
    """Phase 1's limit (a), phase 2: the caustic phase against Bellhop (12 kHz, its Gaussian beams), arrivals matched by
    surface bounces and delay (within 5 us), none clipped. Measured: in the constant-gradient duct (source 10 m,
    receivers 5, 10, 20 m, 300-2000 m) all 105 arrivals' phases agree with Bellhop's within 20 degrees (none carries
    +j); in the thermocline (source 24 m, receivers 10, 24, 40 m, 50-300 m) 70 of 71 agree (the three with +j
    included), one differs by 90 degrees. Held: all in the duct, 95 % in the thermocline. Not held (stated in
    docs/tasks/FLS_REFRACTION.md): a deep sound channel (axis 40 m, 0.5-6 km, up to six turns), where 161 of 293
    agree and the rest differ by 90 or 180 degrees: paths through more than one caustic, which a 0/1 index cannot
    count."""
    exe = _bellhop_or_skip()
    from gpusonar.sim.bellhop import OceanEnvironment, run_bellhop
    if case == "duct":
        z, c, zs, depths, ranges = [0.0, 60.0], [1500.0, 1503.0], 10.0, [5.0, 10.0, 20.0], np.arange(300.0, 2001.0, 50.0)
    else:
        z, c, zs, depths, ranges = THERMO_Z, THERMO_C, 24.0, [10.0, 24.0, 40.0], np.arange(50.0, 301.0, 10.0)
    env = OceanEnvironment(depth=60.0, ssp_depth=np.array(z), ssp_speed=np.array(c), bottom_speed=BOTTOM["speed"],
                           bottom_density=BOTTOM["density"], bottom_attenuation=BOTTOM["attenuation"])
    arr = run_bellhop(env, 12.0e3, zs, np.array(depths), ranges, executable=exe)
    prov = rf.RefractedProvider(1500.0, {"depth": z, "speed": c}, bottom_z=60.0, bottom=BOTTOM, max_order=0, max_turns=6,
                                engine=engine)
    agree, n = 0, 0
    for iz, depth in enumerate(depths):
        es = prov.eigenrays([0, 0, zs], np.column_stack([ranges, np.zeros_like(ranges), np.full_like(ranges, depth)]))
        sol = prov.last
        for ir in range(len(ranges)):
            for k in np.flatnonzero(es.valid[ir]):
                same = np.flatnonzero((arr.n_surface[iz][ir] == es.n_surface[ir, k]) & (arr.n_bottom[iz][ir] == 0))
                if not len(same):
                    continue
                j = same[np.argmin(np.abs(arr.delay[iz][ir][same] - es.delay[ir, k]))]
                if abs(arr.delay[iz][ir][j] - es.delay[ir, k]) > 5e-6:
                    continue
                i = int(np.flatnonzero((sol["point"] == ir) & np.isclose(sol["t"], es.delay[ir, k], rtol=0, atol=1e-12))[0])
                if sol["caustic"][i]:
                    continue
                n += 1
                agree += abs(np.degrees(np.angle(es.amplitude[ir, k] / arr.amplitude[iz][ir][j]))) < 20.0
    assert n > 50
    assert agree == n if case == "duct" else agree >= 0.95 * n, (agree, n)
