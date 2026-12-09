"""The own tracer's curved sound-speed profiles ('S' not-a-knot cubic spline, 'P' PCHIP; sonar-nye6) checked against
themselves, no Bellhop needed: the rays must follow the curve `profile_curve` defines, by its own ray integrals.

The fault (sonar-nye6): until this package an 'S' / 'P' profile was traced as 32 c-linear layers a knot interval
(`resample_profile`). On the summer-mud profile (1522, 1520, 1492, 1490 m/s at 0, 15, 30, 60 m; the twin
`flank_env_summer_mud_60m_spline`) the layered curve missed the spline's own ray geometry by up to 1.4 m in a
bottom-to-bottom cycle (20 m for the ray grazing the 1526.4 m/s maximum at 6.3 m), and the twin's own TL moved by
2.7 dB (incoherent, 90th percentile node by node; 2.1 dB over 480 m range windows) from 32 to 128 layers: not
converged. Since: the cubic is traced as it is (c, c_z and c_zz of one piecewise cubic, `cubic_profile_coefficients`,
both engines) with the automatic step limited to a 16th of the profile's length scale (`curved_step`)."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from gpusonar.sim import bellhop as bh
from gpusonar.sim import own_rays as orr

ZK, CK = [0.0, 15.0, 30.0, 60.0], [1522.0, 1520.0, 1492.0, 1490.0]   # the summer-mud site's four knots
ZS = 10.0


def _env(kind):
    return bh.OceanEnvironment(depth=60.0, ssp_depth=ZK, ssp_speed=CK, ssp_interpolation=kind, bottom_speed=1500.0,
                               bottom_density=1.5, bottom_attenuation=0.2)


def _medium(kind):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return orr.Medium(_env(kind), 5000.0)


def _cycle(kind, xi):
    """Bottom-to-bottom cycle range of the ray of Snell invariant xi in the curve itself: 2 int xi c / sqrt(1 - xi^2
    c^2) dz from the turning depth (or the surface) to the bed (the textbook ray integral, JKPS ch. 3: via
    secondary)."""
    cs = lambda z: float(orr.profile_curve(ZK, CK, kind, [z])[0])            # noqa: E731
    zg = np.linspace(0.0, 60.0, 6001)
    cg = orr.profile_curve(ZK, CK, kind, zg)
    above = np.flatnonzero(cg >= 1.0 / xi)
    zt = 0.0
    if above.size:
        i = above[-1]
        zt = brentq(lambda z: cs(z) - 1.0 / xi, zg[i], zg[i + 1])
    f = lambda z: xi * cs(z) / math.sqrt(max(1.0 - (xi * cs(z)) ** 2, 1e-300))  # noqa: E731
    pts = [p for p in (15.0, 30.0) if zt < p < 60.0]
    return 2.0 * quad(f, zt, 60.0, points=pts or None, limit=500, epsabs=1e-8)[0]


@pytest.mark.parametrize("kind", ["S", "P"])
def test_the_medium_is_the_curve_and_its_derivatives(kind):
    """The tracer's c, c_z and c_zz are `profile_curve` and its first and second derivatives (central differences),
    so a ray's direction and its dynamic spreading see the same curve as its position does. Before sonar-nye6 the
    tracer's c_z was the chord slope of a fine layer and c_zz zero inside it (largest c_z error on this profile at
    32 layers a knot interval: 3.6e-4 s^-1; c_zz up to 0.32 s^-1 missed between layer edges)."""
    med = _medium(kind)
    assert med.curved
    z = np.linspace(0.05, 59.95, 1199)
    z = z[np.min(np.abs(z[:, None] - np.asarray(ZK)[None, :]), axis=1) > 0.02]     # central differences off the knots
    j = med.depth_cell(z)
    k = med.range_cell(np.zeros(len(z)))
    c, cr, cz, crz = med.eval(np.zeros(len(z)), z, k, j)
    d = 1e-3
    ref = orr.profile_curve(ZK, CK, kind, z)
    ref_z = (orr.profile_curve(ZK, CK, kind, z + d) - orr.profile_curve(ZK, CK, kind, z - d)) / (2 * d)
    ref_zz = (orr.profile_curve(ZK, CK, kind, z + d) - 2 * ref + orr.profile_curve(ZK, CK, kind, z - d)) / d ** 2
    assert np.max(np.abs(c - ref)) < 1e-9
    assert np.max(np.abs(cz - ref_z)) < 1e-6
    assert np.max(np.abs(med.czz(z, j) - ref_zz)) < 1e-3
    assert np.all(cr == 0.0) and np.all(crz == 0.0)


@pytest.mark.parametrize("engine", ["numpy", "cpp"])
@pytest.mark.parametrize("kind", ["S", "P"])
def test_ray_cycles_follow_the_curves_own_ray_integrals(kind, engine):
    """Rays from 10 m in the summer-mud profile, launched -3 to 9 deg (through the spline's 1526.4 m/s maximum at
    6.3 m, whose grazing ray leaves at -2.33 deg): the range between the first and the second bed contact is
    the curve's own bottom-to-bottom cycle by quadrature (`_cycle`). Measured (sonar-nye6, the automatic step): within
    0.004 m (S) and 0.001 m (P) at every angle. Before, as 32 c-linear layers a knot interval: up to 1.42 m off (S;
    20.0 m at -2.3 deg); at 128 layers 0.26 m (2.3 m). Bound (set after measuring): 0.05 m, the grazing ray 0.1 m."""
    if engine == "cpp":
        from gpusonar.sim import engine as eng
        if not hasattr(eng.core, "sim_own_rays_trace"):
            pytest.skip("module without the C++ own tracer")
    env = _env(kind)
    cs = float(orr.profile_curve(ZK, CK, kind, [ZS])[0])
    angles = (0.5, 1.0, 2.0, 3.0, 6.0, 9.0, -1.0, -2.0, -2.3, -2.5, -3.0)
    worst = {}
    for a in angles:
        if engine == "numpy":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ray = orr.trace_polylines(env, 5000.0, ZS, 6000.0, [a])[0]["rz"]
            hits = ray[ray[:, 1] > 60.0 - 1e-6, 0]
        else:
            # the C++ trace: the bed contacts are where n_bottom steps up between receiver ranges 0.25 m apart
            rr = np.arange(1.0, 4000.0, 0.25)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tr = orr.trace_on("cpp", env, 5000.0, ZS, rr, (a, a + 1e-6), 2)
            nb = tr["cross"]["n_bottom"][0]
            hits = rr[1:][np.diff(nb) > 0]
        rb = []
        for h in hits:
            if not rb or h - rb[-1] > 1.0:
                rb.append(float(h))
        assert len(rb) >= 2, (a, rb)
        got = rb[1] - rb[0]
        worst[a] = got - _cycle(kind, math.cos(math.radians(a)) / cs)
    print(kind, engine, {a: round(v, 4) for a, v in worst.items()})
    tol = 0.05 if engine == "numpy" else 0.3        # the C++ check reads bed contacts off a 0.25 m receiver comb
    for a, e in worst.items():
        assert abs(e) < (2.0 * tol if a == -2.3 else tol), (a, e)


def test_the_automatic_step_on_a_curved_profile():
    """`curved_step`: a 16th of sqrt(c_min / max |c_zz|): 4.24 m on the summer-mud spline, 3.02 m on its PCHIP; a
    spline through collinear knots has no curvature and keeps the default step (its rays equal the c-linear rays:
    test_own_rays_options.py)."""
    assert abs(orr.curved_step(_medium("S")) - 4.235) < 0.01
    assert abs(orr.curved_step(_medium("P")) - 3.016) < 0.01
    env = bh.OceanEnvironment(depth=100.0, ssp_depth=[0.0, 40.0, 100.0], ssp_speed=[1510.0, 1506.0, 1500.0],
                              ssp_interpolation="S", bottom_speed=1700.0, bottom_density=1.8, bottom_attenuation=0.5)
    assert orr.curved_step(orr.Medium(env, 3000.0)) > 1e6


@pytest.mark.parametrize("kind", ["S", "P"])
def test_the_engines_trace_the_curve_alike(kind):
    """Both engines trace the same cubic: the crossings of a 301-ray fan at three ranges equal to 1e-12 relative."""
    from gpusonar.sim import engine as eng
    if not hasattr(eng.core, "sim_own_rays_trace"):
        pytest.skip("module without the C++ own tracer")
    env = _env(kind)
    rr = np.array([500.0, 1500.0, 3000.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = orr.trace_on("numpy", env, 5000.0, ZS, rr, (-20.0, 20.0), 301)
        b = orr.trace_on("cpp", env, 5000.0, ZS, rr, (-20.0, 20.0), 301)
    assert np.array_equal(a["alpha"], b["alpha"])
    assert np.array_equal(a["cross"]["have"], b["cross"]["have"])
    h = a["cross"]["have"]
    for key in ("z", "tau", "q", "p", "xi", "zeta"):
        x, y = a["cross"][key][h], b["cross"][key][h]
        assert np.max(np.abs(x - y) / np.maximum(np.abs(x), 1e-30)) < 1e-12, key
