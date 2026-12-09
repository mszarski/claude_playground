"""sonar-mrjd: a bed that is not level under the `refracted` tier (sim/refraction_bed.py, libs/sim refraction_bed.cpp;
docs/tasks/FLS_REFRACTION.md "A sloping bed and real bathymetry", docs/PHYSICS_NOTES.md Sec. 47.11).

Each expected value is computed here independently of the code under test, and each tolerance is stated beside it
with the measured worst case (2026-12-09, this machine) it was set from:
(i) a level bed is the flat tier (to the bit) and a slope of zero through the bed solver equals it (to the solver's
root tolerance); (ii) isovelocity over a plane slope equals the image construction of a wedge (mirror the source in
the sloping plane) in delay, amplitude (the N x 2-D spreading: in-plane from the image, cylindrical about the source
across) and arrival angle; (iii) a profile over a slope against our own eigenray tracer (own_rays, imported and
called; it is not edited) and Bellhop as a black box (oracle gate); (iv) reciprocity; (v) continuity as the slope
goes to zero and as a target crosses a vertex of the bed; (vi) the two engines equal; and the hooks: config routing,
ray points on the bed, the reverberation's paths without bed contact."""

import warnings

import numpy as np
import pytest

from gpusonar.sim import engine as sim_engine
from gpusonar.sim import refraction as rf
from gpusonar.sim import refraction_bed as rb
from gpusonar.sim.bathymetry import plane, ridge

THERMO_Z = [0.0, 18.0, 25.0, 60.0]
THERMO_C = [1512.0, 1512.3, 1497.3, 1497.0]
BOTTOM = {"speed": 1650.0, "density": 1.9, "attenuation": 0.8}
HAVE_CPP = sim_engine.HAVE_CPP and hasattr(sim_engine.core, "sim_refracted_bed_trace")


@pytest.fixture(params=["numpy", "cpp"])
def engine(request):
    if request.param == "cpp" and not HAVE_CPP:
        pytest.skip("the C++ engine with the refracted bed trace is not in this module")
    return request.param


def _points(n=300, seed=0, zmax=55.0):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(20.0, 300.0, n), rng.uniform(-100.0, 100.0, n), rng.uniform(1.0, zmax, n)])


def _provider(engine, bathymetry=None, profile=None, **kw):
    prof = profile or {"depth": THERMO_Z, "speed": THERMO_C}
    return rf.RefractedProvider(1499.4, prof, bottom_z=60.0, bottom=BOTTOM, max_order=2, frequency=120e3,
                                engine=engine, bathymetry=bathymetry, **kw)


# --- (i) zero slope ---------------------------------------------------------------------------------------------------

def test_a_level_bed_at_the_water_depth_is_the_flat_tier_to_the_bit(engine):
    src, pts = np.array([0.0, 0.0, 24.0]), _points()
    flat = _provider(engine).eigenrays(src, pts)
    lev = _provider(engine, {"plane": {"depth": 60.0}})
    assert lev.bed is None
    got = lev.eigenrays(src, pts)
    for k in ("delay", "amplitude", "launch", "arrival", "n_surface", "n_bottom", "valid"):
        assert np.array_equal(getattr(flat, k), getattr(got, k)), k


def test_zero_slope_through_the_bed_solver_equals_the_flat_tier(engine):
    """A plane of slope 1e-300 (not level to the code: the bed solver runs) against the flat tier: the same rays;
    delays within 1e-11 s and amplitudes within 1e-9 relative (measured 1.0e-12 s and 1.4e-11: the root closing's
    tolerance, 1e-11 of the range in x)."""
    src, pts = np.array([0.0, 0.0, 24.0]), _points()
    flat = _provider(engine).eigenrays(src, pts)
    bed = _provider(engine, {"plane": {"depth": 60.0, "slope": [0.0, 1e-300]}})
    assert bed.bed is not None
    got = bed.eigenrays(src, pts)
    assert got.delay.shape == flat.delay.shape
    assert np.array_equal(got.valid, flat.valid)
    assert np.array_equal(got.n_bottom, flat.n_bottom) and np.array_equal(got.n_surface, flat.n_surface)
    assert np.max(np.abs(got.delay - flat.delay)) < 1e-11
    assert np.max(np.abs(got.amplitude - flat.amplitude)) < 1e-9 * np.max(np.abs(flat.amplitude))


# --- (ii) the wedge's images ------------------------------------------------------------------------------------------

def _mirror_bed(p, h0, s):
    n = np.array([s, -1.0]) / np.hypot(s, 1.0)
    return p - 2.0 * ((s * p[0] - p[1] + h0) / np.hypot(s, 1.0)) * n


def _image(seq, src, h0, s):
    img = np.asarray(src, dtype=float)
    for w in seq:
        img = np.array([img[0], -img[1]]) if w == "s" else _mirror_bed(img, h0, s)
    return img


@pytest.mark.parametrize("slope", [-0.05, 0.04])
def test_isovelocity_over_a_plane_slope_is_the_wedge_image_construction(engine, slope):
    """Delay |P - S'| / c, arrival direction (P - S') / |P - S'|, amplitude sqrt(cos a_s / (R |P - S'|)) (in-plane
    spreading from the image, cylindrical across the plane about the source: N x 2-D) for the bed (b), surface-bed and
    bed-surface images, on the dip bearing. Tolerances: delay 1e-12 s (measured 1.8e-15), sine of arrival 1e-12
    (1.4e-15), amplitude 1e-8 relative (6.6e-11)."""
    c, h0, zs = 1500.0, 40.0, 10.0
    rr = np.array([30.0, 80.0, 150.0, 260.0, 400.0])
    zt = np.array([5.0, 20.0, 25.0, 12.0, 8.0])
    prof = rf.LayeredProfile([0.0, h0 + 30.0], [c, c], h0 + 30.0)
    secs = rb.make_sections(plane(h0, (slope, 0.0)), (0.0, 0.0), np.zeros(1), np.array([rr.max()]), True, 2.0, 1e-3)
    zt = np.minimum(zt, secs.depth(np.zeros(len(rr), int), rr) - 1.0)
    sol = rb.solve_bed(engine, prof, zs, zt, rr, np.zeros(len(rr), int), secs, 2, 0)
    found = 0
    for i in range(len(rr)):
        p = np.array([rr[i], zt[i]])
        rows = np.flatnonzero(sol["point"] == i)
        for seq in (["b"], ["s", "b"], ["b", "s"]):
            img = _image(seq, [0.0, zs], h0, slope)
            dist = np.linalg.norm(p - img)
            cand = [k for k in rows if sol["n_surface"][k] == seq.count("s") and sol["n_bottom"][k] == 1
                    and abs(sol["t"][k] - dist / c) < 1e-9]
            assert len(cand) == 1, (i, seq)
            k = cand[0]
            found += 1
            assert abs(sol["t"][k] - dist / c) < 1e-12
            assert abs(sol["sin_arrival"][k] - (p - img)[1] / dist) < 1e-12
            expect = np.sqrt(np.cos(abs(sol["a"][k])) / (rr[i] * dist))
            assert abs(sol["amplitude"][k] / expect - 1.0) < 1e-8
    assert found == 15


# --- (iii) a profile over a slope: our eigenray tracer, and Bellhop -----------------------------------------------------

def _slope_case():
    h0, s, zs = 50.0, -0.03, 24.0
    rr = np.array([80.0, 150.0, 220.0, 300.0])
    zt = np.array([30.0, 20.0, 35.0, 10.0])
    prof = rf.LayeredProfile(THERMO_Z, THERMO_C, h0)
    secs = rb.make_sections(plane(h0, (s, 0.0)), (0.0, 0.0), np.zeros(1), np.array([rr.max()]), True, 2.0, 1e-3)
    sol = rb.solve_bed("numpy", prof, zs, zt, rr, np.zeros(len(rr), int), secs, 2, 2)
    from gpusonar.sim.bellhop import OceanEnvironment
    env = OceanEnvironment(depth=h0, ssp_depth=np.array([0.0, 18.0, 25.0, h0]),
                           ssp_speed=np.array([1512.0, 1512.3, 1497.3, float(prof.c(h0))]), bottom_speed=1650.0,
                           bottom_density=1.9, bottom_attenuation=0.8, bathymetry=[[0.0, h0], [400.0, h0 + s * 400.0]])
    return sol, env, zs, zt, rr


def _compare_arrivals(sol, arrivals_of, zt, rr, dt_tol, db_tol):
    n = 0
    for i in range(len(rr)):
        arr = arrivals_of(i)
        t, ns, nb, amp = (np.asarray(v[0][0]) for v in (arr.delay, arr.n_surface, arr.n_bottom, arr.amplitude))
        for k in np.flatnonzero(sol["point"] == i):
            cand = np.flatnonzero((ns == sol["n_surface"][k]) & (nb == sol["n_bottom"][k]))
            assert len(cand), (i, sol["n_surface"][k], sol["n_bottom"][k])
            j = cand[np.argmin(np.abs(t[cand] - sol["t"][k]))]
            assert abs(t[j] - sol["t"][k]) < dt_tol, (i, k)
            if sol["n_bottom"][k] == 0:
                assert abs(20.0 * np.log10(abs(amp[j]) / sol["amplitude"][k])) < db_tol, (i, k)
            n += 1
    return n


def test_a_profile_over_a_slope_against_our_eigenray_tracer():
    """The thermocline over a bed rising 3 % ahead (50 m at the source), to four points: every path of ours (to 2
    bounces, 2 turns) is among own_rays' arrivals of the same bounce counts (the eigenray tier's tracer over the same
    section; hat beams) within 1e-7 s (measured 3.7e-8 s: own_rays' ray-pair interpolation); paths without a bed
    contact (no bed coefficient in ours here) within 1 dB (measured 0.46 dB)."""
    from gpusonar.sim import own_rays
    sol, env, zs, zt, rr = _slope_case()
    n = _compare_arrivals(sol, lambda i: own_rays.arrivals(env, 120e3, zs, [zt[i]], [rr[i]]), zt, rr, 1e-7, 1.0)
    assert n >= 15


def test_a_profile_over_a_slope_against_bellhop():
    """The case above against Bellhop as a black box (a separate program; the oracle gate): every path of ours among
    Bellhop's arrivals of the same bounce counts within 3e-6 s (measured 1.5e-6 s: Bellhop's arrivals come from its
    beams' interpolation), paths without a bed contact within 2 dB (measured 1.37 dB, the direct path at 300 m in the
    thermocline's refraction; the rest within 0.04 dB)."""
    from gpusonar.sim import bellhop as bh
    if bh.find_bellhop() is None:
        pytest.skip("Bellhop not available (GPUSONAR_BELLHOP)")
    sol, env, zs, zt, rr = _slope_case()
    n = _compare_arrivals(sol, lambda i: bh.run_bellhop(env, 120e3, zs, [zt[i]], [rr[i]]), zt, rr, 3e-6, 2.0)
    assert n >= 15


# --- (iv) reciprocity, (v) continuity ------------------------------------------------------------------------------------

def test_reciprocity_over_a_plane_slope(engine):
    """Source and point exchanged over the same 3-D plane bed (the section reverses itself): the same paths and bounce
    counts, delays within 1e-11 s (measured 2e-13 s). Amplitude: N x 2-D is reciprocal in the plane and not across it
    (the spreading across is cylindrical about whichever end is the source, as in a 2-D Bellhop run), so
    |A_fwd / A_back|^2 = p_fwd / p_back with p = cos(launch) / c at each launch (both 1 over a level bed; isovelocity
    over a plane slope: the image construction's cos(a_s) / cos(a_s') for the two directions): within 1e-6 (measured
    1e-10). The thermocline, a 2 % slope, bottom coefficients at the local grazing angles included."""
    bathy = {"plane": {"depth": 60.0, "slope": [-0.02, 0.0]}}
    a_pos, b_pos = np.array([0.0, 0.0, 24.0]), np.array([180.0, 0.0, 40.0])
    pf, pb = _provider(engine, bathy, max_turns=2), _provider(engine, bathy, max_turns=2)
    fwd = pf.eigenrays(a_pos, b_pos[None, :])
    back = pb.eigenrays(b_pos, a_pos[None, :])
    kf, kb = np.flatnonzero(fwd.valid[0]), np.flatnonzero(back.valid[0])
    assert len(kf) == len(kb) >= 3
    of, ob = np.argsort(fwd.delay[0, kf]), np.argsort(back.delay[0, kb])
    kf, kb = kf[of], kb[ob]
    assert np.max(np.abs(fwd.delay[0, kf] - back.delay[0, kb])) < 1e-11
    assert np.array_equal(fwd.n_bottom[0, kf], back.n_bottom[0, kb])
    assert (fwd.n_bottom[0, kf] > 0).sum() >= 2
    p_f = np.sqrt(1.0 - fwd.launch[0, kf, 2] ** 2) / pf.speed_at(24.0)
    p_b = np.sqrt(1.0 - back.launch[0, kb, 2] ** 2) / pb.speed_at(40.0)
    ratio = (np.abs(fwd.amplitude[0, kf]) / np.abs(back.amplitude[0, kb])) ** 2
    assert np.max(np.abs(ratio / (p_f / p_b) - 1.0)) < 1e-6


def test_continuity_as_the_slope_goes_to_zero(engine):
    """Slopes 1e-6 and 1e-8 against the flat tier: the same rays, and the change goes to zero with the slope (first
    order: the largest delay change at 1e-8 is within 2 % of a hundredth of that at 1e-6, plus the root tolerance
    1e-11 s; measured 1.1e-7 s at 1e-6, a bed bounce 288 m out)."""
    src, pts = np.array([0.0, 0.0, 24.0]), _points(150, seed=3)
    flat = _provider(engine).eigenrays(src, pts)
    dts = []
    for slope in (1e-6, 1e-8):
        got = _provider(engine, {"plane": {"depth": 60.0, "slope": [slope, 0.0]}}).eigenrays(src, pts)
        assert np.array_equal(got.valid, flat.valid)
        dts.append(np.max(np.abs(got.delay - flat.delay)))
    assert dts[0] < 2e-7
    assert dts[1] < 0.0102 * dts[0] + 1e-11


def test_continuity_as_a_target_crosses_a_vertex_of_the_bed(engine):
    """A bed with a vertex at 100 m (40 m deep there, 45 m at the source, level beyond): a point 1 m above the bed
    moved through the vertex by 2e-6 m keeps its paths, delays within 1.4e-9 s (a straight move of 2e-6 m changes a
    delay by at most 2e-6 / 1497 = 1.34e-9 s; measured 1.32e-9) and amplitudes within 1e-5 relative (1.3e-7)."""
    prof = rf.LayeredProfile(THERMO_Z, THERMO_C, 45.0)
    secs = rb.Sections([0, 3], [0.0, 100.0, 100.0 + rb.TERMINAL], [45.0, 40.0, 40.0])
    rr = np.array([100.0 - 1e-6, 100.0 + 1e-6])
    sol = rb.solve_bed(engine, prof, 24.0, np.full(2, 39.0), rr, np.zeros(2, int), secs, 2, 2)
    a, b = (np.flatnonzero(sol["point"] == i) for i in (0, 1))
    assert len(a) == len(b) >= 3
    assert np.array_equal(sol["n_bottom"][a], sol["n_bottom"][b])
    assert np.max(np.abs(sol["t"][a] - sol["t"][b])) < 1.4e-9
    assert np.max(np.abs(sol["amplitude"][a] / sol["amplitude"][b] - 1.0)) < 1e-5


# --- (vi) both engines --------------------------------------------------------------------------------------------------

@pytest.mark.skipif(not HAVE_CPP, reason="the C++ engine with the refracted bed trace is not in this module")
@pytest.mark.parametrize("bed_kind", ["plane", "ridge"])
def test_the_trace_is_the_same_on_both_engines(bed_kind):
    """20000 random rays (up to 4 contacts) over 40 sections: integer fields and validity equal; x within 1e-9 m,
    delays 1e-13 s, sines 1e-8 (measured 5.4e-11 m, 3.6e-14 s, 1.6e-9 at a turning point: np.arctan2 and libm's
    differ by an ulp, and the crossing is closed to 1e-12 m of G)."""
    prof = rf.LayeredProfile(THERMO_Z + [70.0], THERMO_C + [1496.9], 70.0)
    rng = np.random.default_rng(2)
    n = 20000
    a = rng.uniform(1e-3, 1.4, n)
    d0 = rng.choice([-1, 1], n)
    m = rng.integers(0, 5, n)
    r = rng.uniform(10.0, 400.0, n)
    bed, is_plane = ((plane(60.0, (0.03, -0.02)), True) if bed_kind == "plane"
                     else (ridge(66.0, 8.0, (150.0, 0.0), 90.0, 12.0), False))
    secs = rb.make_sections(bed, (0.0, 0.0), rng.uniform(-1.0, 1.0, 40), np.full(40, 500.0), is_plane, 2.0, 1e-3)
    sec = rng.integers(0, 40, n)
    zt = np.minimum(rng.uniform(0.0, 60.0, n), secs.depth(sec, r) - 1e-3)
    ab = np.linspace(0.02, 0.04, prof.n_layers)
    o1 = rb.trace(prof, 24.0, a, d0, m, zt, sec, secs, ab, 4)
    o2 = rb.trace_on("cpp", prof, 24.0, a, d0, m, zt, sec, secs, ab, 4)
    assert (o1["n_bottom"] > 0).mean() > 0.5
    for k in ("valid", "n_surface", "n_bottom", "turns"):
        assert np.array_equal(np.asarray(o1[k]).astype(int), np.asarray(o2[k]).astype(int)), k
    for k, tol in (("x", 1e-9), ("t", 1e-13), ("l", 1e-9), ("att", 1e-10), ("sin_arrival", 1e-8), ("p", 1e-15),
                   ("p_surface", 1e-15), ("bed_grazing", 1e-12)):
        x1, x2 = np.asarray(o1[k], float), np.asarray(o2[k], float)
        assert np.array_equal(np.isnan(x1), np.isnan(x2)), k
        f = ~np.isnan(x1)
        assert np.max(np.abs(x1[f] - x2[f])) < tol, k


@pytest.mark.skipif(not HAVE_CPP, reason="the C++ engine with the refracted bed trace is not in this module")
def test_the_eigenrays_are_the_same_on_both_engines():
    """The provider over a ridge across the look: the same rays; delays within 1e-11 s, amplitudes 1e-8 relative."""
    src, pts = np.array([0.0, 0.0, 24.0]), _points(200, seed=5)
    bathy = {"ridge": {"depth": 60.0, "height": 6.0, "point": [150.0, 0.0], "azimuth_deg": 90.0, "sigma": 12.0}}
    a = _provider("numpy", bathy).eigenrays(src, pts)
    b = _provider("cpp", bathy).eigenrays(src, pts)
    assert np.array_equal(a.valid, b.valid) and np.array_equal(a.n_bottom, b.n_bottom)
    assert np.max(np.abs(a.delay - b.delay)) < 1e-11
    assert np.max(np.abs(a.amplitude - b.amplitude)) < 1e-8 * np.max(np.abs(a.amplitude))


# --- the hooks -------------------------------------------------------------------------------------------------------------

def test_ray_points_follow_the_path_and_touch_the_bed_at_the_bounce(engine):
    """Isovelocity over a plane slope: every polyline (n = 400) starts at the source, ends at the point, never goes
    below the bed by more than 1e-6 m, and a bed-bounce one comes within half a sample spacing times twice the
    steepest slope of its legs of the bed (the corner falls between samples)."""
    iso = {"depth": [0.0, 80.0], "speed": [1500.0, 1500.0]}
    prov = _provider(engine, {"plane": {"depth": 60.0, "slope": [-0.04, 0.0]}}, profile=iso)
    src, pts = np.array([0.0, 0.0, 20.0]), np.array([[150.0, 0.0, 30.0], [250.0, 5.0, 15.0]])
    prov.eigenrays(src, pts)
    sol = prov.last
    rz = prov.bed_ray_points(sol, None, 400)
    for k in range(len(sol["point"])):
        pt = sol["point"][k]
        rng = np.hypot(*(pts[pt, :2] - src[:2]))
        assert abs(rz[k, 0, 1] - 20.0) < 1e-9 and abs(rz[k, -1, 1] - pts[pt, 2]) < 1e-6
        assert abs(rz[k, -1, 0] - rng) < 1e-9
        bed_z = 60.0 - 0.04 * rz[k, :, 0] * (pts[pt, 0] - src[0]) / rng
        gap = bed_z - rz[k, :, 1]
        assert gap.min() > -1e-6
        if sol["n_bottom"][k] > 0:
            spacing = rng / 400.0
            steep = np.max(np.abs(np.diff(rz[k, :, 1]) / np.diff(rz[k, :, 0])))
            assert gap.min() < 0.5 * spacing * 2.0 * steep + 1e-6


def test_reverberation_gets_only_paths_without_a_bed_contact(engine):
    from gpusonar.sim import reverb_relief
    prov = _provider(engine, {"plane": {"depth": 60.0, "slope": [-0.01, 0.0]}})
    assert reverb_relief._refracted_with_bed(prov) is prov
    assert reverb_relief._refracted_with_bed(_provider(engine)) is None
    src, pts = np.array([0.0, 0.0, 24.0]), _points(100, seed=7)
    full = prov.eigenrays(src, pts)
    with prov.bed_bounces(False):
        part = prov.eigenrays(src, pts)
    assert (full.valid & (full.n_bottom > 0)).any()
    assert not (part.valid & (part.n_bottom > 0)).any()
    # the paths without a bed contact are the same either way
    for i in range(len(pts)):
        a = np.sort(full.delay[i][full.valid[i] & (full.n_bottom[i] == 0)])
        b = np.sort(part.delay[i][part.valid[i]])
        assert np.array_equal(a, b)


def test_a_crest_blocks_the_direct_path_to_a_point_behind_it(engine):
    """Relief shadowing on the paths themselves: a ridge 20 m high (crest 30 m deep) 100 m ahead hides a point 2 m
    above the bed behind it from a sonar at 35 m on the direct path; the flat bed does not."""
    iso = {"depth": [0.0, 60.0], "speed": [1500.0, 1500.0]}
    bathy = {"ridge": {"depth": 50.0, "height": 20.0, "point": [100.0, 0.0], "azimuth_deg": 90.0, "sigma": 8.0}}
    src, pt = np.array([0.0, 0.0, 35.0]), np.array([[200.0, 0.0, 48.0]])
    prov = rf.RefractedProvider(1500.0, iso, bottom_z=50.0, bottom=BOTTOM, max_order=1, engine=engine, bathymetry=bathy)
    flat = rf.RefractedProvider(1500.0, iso, bottom_z=50.0, bottom=BOTTOM, max_order=1, engine=engine)
    es, ef = prov.eigenrays(src, pt), flat.eigenrays(src, pt)
    direct = lambda e: (e.valid[0] & (e.n_bottom[0] == 0) & (e.n_surface[0] == 0)).any()  # noqa: E731
    assert direct(ef) and not direct(es)


def test_the_scenario_bathymetry_reaches_the_refracted_tier_only_where_given():
    from gpusonar.config import load_scenario_config
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = load_scenario_config("fls_170k_traffic_realenv", None, expand=True)
        old = load_scenario_config("fls_120k_thermocline", None, expand=True)
    assert cfg["propagation"].get("bathymetry") == {"plane": {"depth": 60.0, "slope": [-0.01, 0.0], "point": [0.0, 0.0]}}
    assert "bathymetry" not in old["propagation"]


def test_the_terrace_scene_moves_the_bottom_bounce_multipath(engine):
    """fls_120k_thermocline_terrace against its bed made level (the flat tier): the sphere below the thermocline 1 m
    over the terrace has its bed-bounce path 0.15 ms after the direct (flat: 3.5 ms; measured 0.147 and 3.535 ms); the
    sphere above the thermocline gets a second bed path (off the scarp); and one ping of the three spheres alone differs
    from the flat bed's record by more than 10 % rms (measured below)."""
    import copy
    from gpusonar.config import load_scenario_config
    from gpusonar.sim.propagation import make_provider
    from gpusonar.sim.simulator import run_scenario
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = load_scenario_config("fls_120k_thermocline_terrace", None, expand=True)
    opt = dict(cfg["propagation"], engine=engine)
    bed = make_provider("refracted", 1499.443, opt)
    opt.pop("bathymetry")
    flat = make_provider("refracted", 1499.443, opt)
    src = np.array([0.0, 0.0, 24.0])
    pts = np.array([[200.0, -20.0, 45.0], [150.0, 20.0, 8.0]])
    eb, ef = bed.eigenrays(src, pts), flat.eigenrays(src, pts)

    def lag(es, i):
        v = es.valid[i]
        direct = es.delay[i][v & (es.n_bottom[i] == 0) & (es.n_surface[i] == 0)].min()
        return es.delay[i][v & (es.n_bottom[i] == 1) & (es.n_surface[i] == 0)] - direct
    assert np.all(lag(ef, 0) > 3.0e-3) and len(lag(ef, 0)) == 1
    assert len(lag(eb, 0)) == 1 and lag(eb, 0)[0] < 0.3e-3
    assert len(lag(ef, 1)) == 1 and len(lag(eb, 1)) == 2

    def one_ping(with_bed):
        c = copy.deepcopy(load_scenario_config("fls_120k_thermocline_terrace", None, expand=False))
        if not with_bed:
            c.pop("bathymetry")
        c["reverberation"] = []
        c["pings"] = {"count": 1, "interval": 0.5}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = run_scenario(c, engine=engine)
        return np.asarray(r.records[0].samples.array)
    a, b = one_ping(False), one_ping(True)
    assert np.sqrt(np.sum(np.abs(a - b) ** 2) / np.sum(np.abs(a) ** 2)) > 0.1
