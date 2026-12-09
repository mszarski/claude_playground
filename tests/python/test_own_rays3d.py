"""Our own 3-D ray tracer (`propagation.paths: own3d` on the `eigenray3d` tier; sim/own_rays3d.py; sonar-0r95).

Oracles that need no external program (docs/tasks/OWN_RAYS_3D.md section 4):
(a) the 2-D own tracer (sim/own_rays.py) where nothing varies across the bearing: a range-independent profile over a
    level bed, and an axisymmetric (radial, piecewise-linear) bed about the source: N x 2-D is then the exact answer;
(b) horizontal refraction over an ideal wedge: the image solution (exact for a wedge of angle pi / N with
    pressure-release boundaries; images computed here, independently), the invariant along the apex (p_y) and the
    out-of-plane turn of one bounce (bathymetry.out_of_plane_turn);
(c) a constant horizontal sound-speed gradient: rays are circle arcs (closed form, computed here).
Bellhop3D as a black box is tests/python/test_own_rays3d_vs_bellhop3d.py (oracle-gated)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from gpusonar.sim import bellhop as bh
from gpusonar.sim import own_rays as orr
from gpusonar.sim import own_rays3d as o3
from gpusonar.sim.bathymetry import out_of_plane_turn, plane, polar

PROFILE = dict(depth=200.0, ssp_depth=[0.0, 50.0, 120.0, 200.0], ssp_speed=[1500.0, 1495.0, 1490.0, 1492.0],
               bottom_speed=1650.0, bottom_density=1.8, bottom_attenuation=0.5)


def _compare(a2, a3, rd, rr, ib=0, floor=0.1):
    """Per arrival of the 2-D run within `floor` of its node's strongest, the 3-D arrival of the same bounce counts and
    nearest delay: |level| dB, |phase| deg, |delay| s, |launch| rad, |arrival declination| rad; and the 3-D minus
    2-D incoherent sums (dB) per node. Misses are counted."""
    worst = np.zeros(5)
    inc, n, miss = [], 0, 0
    for iz in range(len(rd)):
        for ir in range(len(rr)):
            key = (ib, iz, ir)
            A2, T2 = a2.amplitude[iz][ir], a2.delay[iz][ir]
            A3, T3 = a3.amplitude[key], a3.delay[key]
            inc.append(10.0 * math.log10(np.sum(np.abs(A3) ** 2) / np.sum(np.abs(A2) ** 2)))
            for k in range(len(A2)):
                if abs(A2[k]) < floor * np.abs(A2).max():
                    continue
                m = (a3.n_surface[key] == a2.n_surface[iz][ir][k]) & (a3.n_bottom[key] == a2.n_bottom[iz][ir][k])
                if not m.any():
                    miss += 1
                    continue
                j = np.flatnonzero(m)[np.argmin(np.abs(T3[m] - T2[k]))]
                worst = np.maximum(worst, [abs(20 * math.log10(abs(A3[j]) / abs(A2[k]))),
                                           abs(math.degrees(np.angle(A3[j] / A2[k]))), abs(T3[j] - T2[k]),
                                           abs(a3.source_decl[key][j] - a2.launch_angle[iz][ir][k]),
                                           abs(a3.receiver_decl[key][j] - a2.arrival_angle[iz][ir][k])])
                n += 1
    return worst, np.asarray(inc), n, miss


def test_range_independent_reduces_to_the_2d_tracer():
    """(a) A refracting profile (three c-linear layers) over a level bed: the 3-D tracer's arrivals on the bearing of a
    ray of its fan against the 2-D tracer's (sim/own_rays.py `construction="pair"`, the same fan of declinations).
    `tube="drt"` against the 2-D `tube="drt"` and `tube="fd"` against the 2-D `tube="pair"`: the same physics, so the
    same numbers. Measured (ours): every arrival found, phase 0.000 deg; level 0.0000 dB (drt) and within 0.0102 dB
    (fd: the 2-D pair takes the tube's obliquity from its first ray, the triangle from the interpolated direction); delay within 2.1e-6 s, which
    is the 2-D tracer's second-order delay term (it keeps only the normal part, p n^2 / 2q): against the 2-D tracer at
    20 times the rays the 3-D delays are within 9e-8 s and the 2-D ones within 2.0e-6 s. Bounds: 0.001 dB (drt), 0.05 dB (fd), 0.1 deg,
    3e-6 s, 1e-4 rad; the arrival azimuth is the bearing within 1e-9 rad."""
    env = bh.OceanEnvironment(**PROFILE)
    f, zs = 2000.0, 40.0
    rr, rd = np.array([1000.0, 3000.0]), np.array([25.0, 77.0, 150.0])
    tr2 = orr.trace(env, f, zs, rr, (-30.0, 30.0), 121)
    tr3 = o3.trace3d(env, f, (0.0, 0.0, zs), rr, angles=(-30.0, 30.0), n_alpha=121, beta_deg=(89.0, 91.0), n_beta=3)
    for tube2, tube3 in (("drt", "drt"), ("pair", "fd")):
        a2 = orr.arrivals(env, f, zs, rd, rr, 121, (-30.0, 30.0), traced=tr2, construction="pair", tube=tube2)
        a3 = o3.arrivals3d(tr3, [90.0], rd, tube=tube3)
        worst, inc, n, miss = _compare(a2, a3, rd, rr, floor=0.0)
        assert n > 60 and miss == 0, (n, miss)
        assert worst[0] < (0.001 if tube3 == "drt" else 0.05) and worst[1] < 0.1 and worst[2] < 3e-6, (tube3, worst)
        assert worst[3] < 1e-4 and worst[4] < 1e-4, (tube3, worst)
        assert np.all(np.abs(inc) < 0.01), inc
        az = np.concatenate([a3.receiver_azim[k] for k in a3.keys()])
        assert np.all(np.abs(az - np.pi / 2) < 1e-9)


def test_axisymmetric_bed_reduces_to_the_2d_tracer():
    """(a) A bed that changes only with range from the source (a cone and a sill, piecewise linear in range: sim/
    bathymetry.py `polar`), the same profile: every ray stays in its vertical plane, so the 3-D run on a bearing is the
    2-D run over that bed (`tube="fd"` against the 2-D `tube="pair"`, which both take the spreading from neighbouring
    rays). Measured (ours, 241 declinations): levels median 0.0004 dB, at most 0.05 dB; incoherent sums within 0.07 dB;
    delays within 7.5e-6 s (the 2-D second-order term, as above, and rays that meet the bed within a metre of a
    vertex, where the 3-D bed's numerical gradient is rounded). Bounds: median 0.01 dB, max 0.2 dB, sums 0.15 dB,
    1e-5 s; the 3-D rays leave their vertical plane by less than 1e-9 rad."""
    rp, dp = [0.0, 1000.0, 2200.0, 3500.0], [90.0, 150.0, 140.0, 200.0]
    kw = dict(PROFILE)
    env3 = bh.OceanEnvironment(**kw)
    kw["bathymetry"] = np.c_[rp, dp].tolist()
    env2 = bh.OceanEnvironment(**kw)
    f, zs = 2000.0, 40.0
    rr, rd = np.array([1500.0, 3000.0]), np.array([25.0, 60.0, 120.0])
    a2 = orr.arrivals(env2, f, zs, rd, rr, 241, (-30.0, 30.0), construction="pair", tube="pair")
    tr3 = o3.trace3d(env3, f, (0.0, 0.0, zs), rr, bathymetry=polar(rp, dp), angles=(-30.0, 30.0), n_alpha=241,
                     beta_deg=(89.5, 90.5), n_beta=3)
    a3 = o3.arrivals3d(tr3, [90.0], rd)
    worst, inc, n, miss = _compare(a2, a3, rd, rr)
    assert n > 70 and miss == 0
    assert worst[0] < 0.2 and worst[2] < 1e-5, worst
    assert np.all(np.abs(inc) < 0.15), inc
    az = np.concatenate([a3.receiver_azim[k] for k in a3.keys()])
    assert np.all(np.abs(az - np.pi / 2) < 1e-9)


def test_paraxial_tube_against_neighbouring_rays_over_a_curved_bed():
    """The paraxial tube J (docs/tasks/OWN_RAYS_3D.md sections 2.2 and 2.3: the reflection's curvature terms, the
    interface kicks of a 3-layer profile) against the finite difference of three rays traced on their own, launched
    1e-6 rad apart in declination and azimuth, crossing 3 km over a Gaussian seamount beside the bearing (2 to 8 bed
    bounces off its flank, rays turned up to 68 degrees out of their plane). Measured (ours): within 4.4e-5 relative
    over 24 ray families (the finite difference's own error). Bound 2e-4."""
    from gpusonar.sim.bathymetry import seamount
    env = bh.OceanEnvironment(**PROFILE)
    bed = seamount(200.0, 140.0, (300.0, 1500.0), 500.0)
    h = 1e-6
    a0, b0 = np.array([3.0, 6.0, 9.0, 12.0, 15.0, 20.0]), np.array([84.0, 87.0, 90.0, 93.0])
    al, be = np.sort(np.r_[a0, a0 + np.degrees(h)]), np.sort(np.r_[b0, b0 + np.degrees(h)])
    tr = o3.trace3d(env, 2000.0, (0.0, 0.0, 40.0), [3000.0], bathymetry=bed, n_alpha=al, n_beta=be, max_crossings=1)
    cr, nb_ = tr["cross"], len(be)
    at = {int(r): k for k, r in enumerate(cr["ray"])}
    rel, bounces, turn = [], [], []
    for i in range(0, len(al), 2):
        for j in range(0, len(be), 2):
            rays = (i * nb_ + j, (i + 1) * nb_ + j, i * nb_ + j + 1)
            if not all(r in at for r in rays):
                continue
            k0, ka, kb = (at[r] for r in rays)
            if len({(int(cr["ns"][k]), int(cr["nb"][k])) for k in (k0, ka, kb)}) > 1:
                continue
            pos = [np.array([cr["x"][k], cr["y"][k], cr["z"][k]]) for k in (k0, ka, kb)]
            J = float(np.dot(cr["t"][k0], np.cross((pos[2] - pos[0]) / h, (pos[1] - pos[0]) / h)))
            rel.append(abs(cr["J"][k0] / J - 1.0))
            bounces.append(int(cr["nb"][k0]))
            turn.append(abs(math.degrees(math.atan2(cr["t"][k0][1], cr["t"][k0][0])) - 90.0))
    assert len(rel) >= 20 and max(bounces) >= 6 and max(turn) > 30.0, (len(rel), max(bounces), max(turn))
    assert max(rel) < 2e-4, max(rel)


# --- (b) the wedge -------------------------------------------------------------------------------------------------------

N_WEDGE = 30                       # the wedge angle pi / 30 = 6 degrees


def _wedge_images(xs, zs, xr, zr, n=N_WEDGE):
    """The 2N images of a source in a wedge of angle pi / n about its apex (x = z = 0, the apex along y; surface z = 0,
    bed z = x tan(pi / n)), each with the surface and bed reflections of its path to (xr, zr) (the wedge boundaries
    its unfolded straight line crosses, k theta, even k the surface) (ours, the method of images)."""
    th = math.pi / n
    rs, phs, phr = math.hypot(xs, zs), math.atan2(zs, xs), math.atan2(zr, xr)
    out = []
    for k in range(n):
        for sgn in (1, -1):
            psi = sgn * phs + 2 * k * th
            psi = phr + float(np.angle(np.exp(1j * (psi - phr))))
            lo, hi = sorted((phr, psi))
            ks = [m for m in range(math.ceil(lo / th) - 1, math.floor(hi / th) + 2) if lo + 1e-12 < m * th < hi - 1e-12]
            out.append((rs * math.cos(psi), rs * math.sin(psi), sum(1 for m in ks if m % 2 == 0), sum(1 for m in ks if m % 2)))
    return out


def test_ideal_wedge_against_the_image_solution():
    """(b) Isovelocity water in a 6 degree wedge with a pressure-release surface and a pressure-release bed (the
    image solution is exact for pi / N wedges; the 3-D fan has to turn rays across the slope at every bed bounce to
    find them). Every image path with up to 4 reflections, at 3 bearings, 3 depths and 3 ranges along the slope:
    delay |x_r - x_image| / c, amplitude (-1)^(ns + nb) / |x_r - x_image|. Measured (ours, 121 x 81 rays): 234 paths,
    none missed, delay within 3e-7 s, level within 0.07 dB, phase 0.00 deg. Bounds: none missed, 1e-6 s, 0.25 dB,
    0.5 deg."""
    th = math.pi / N_WEDGE
    c, d0, zs = 1500.0, 200.0, 100.0
    xs = d0 / math.tan(th)
    env = bh.OceanEnvironment(depth=d0, sound_speed=c, bottom_speed=1700.0, bottom_density=1.8, bottom_attenuation=0.5)
    rr, brg, rd = np.array([1000.0, 2500.0, 4000.0]), np.array([80.0, 90.0, 97.0]), np.array([30.0, 90.0, 150.0])
    tr = o3.trace3d(env, 1000.0, (xs, 0.0, zs), rr, bathymetry=plane(d0, (math.tan(th), 0.0), (xs, 0.0)),
                    angles=(-60.0, 60.0), n_alpha=121, beta_deg=(30.0, 150.0), n_beta=121,
                    bottom=lambda g: -np.ones(np.shape(g), complex), max_bounces=40)
    a3 = o3.arrivals3d(tr, brg, rd)
    worst, n, miss = np.zeros(3), 0, []
    for ib, b in enumerate(brg):
        for iz, zr in enumerate(rd):
            for ir, R in enumerate(rr):
                xr, yr = xs + R * math.cos(math.radians(b)), R * math.sin(math.radians(b))
                if zr >= xr * math.tan(th):
                    continue
                key = (ib, iz, ir)
                for xi, zi, ns, nb in _wedge_images(xs, zs, xr, zr):
                    if ns + nb > 4:
                        continue
                    d = math.sqrt((xr - xi) ** 2 + yr ** 2 + (zr - zi) ** 2)
                    m = (a3.n_surface[key] == ns) & (a3.n_bottom[key] == nb)
                    if not m.any():
                        miss.append((key, ns, nb))
                        continue
                    j = np.flatnonzero(m)[np.argmin(np.abs(a3.delay[key][m] - d / c))]
                    a = a3.amplitude[key][j]
                    worst = np.maximum(worst, [abs(a3.delay[key][j] - d / c), abs(20 * math.log10(abs(a) * d)),
                                               abs(math.degrees(np.angle(a * d * (-1.0) ** (ns + nb))))])
                    n += 1
    assert n > 200 and not miss, (n, miss[:5])
    assert worst[0] < 1e-6 and worst[1] < 0.25 and worst[2] < 0.5, worst


def test_across_slope_invariant_and_the_out_of_plane_turn():
    """(b) Over a bed that slopes only along x (the wedge's), with water that changes only with depth, nothing depends
    on y: the slowness along the apex, p_y = cos(declination) sin(azimuth) / c, is a ray invariant (translation
    symmetry; ours). Held at every crossing of every ray within 1e-9 relative, through refraction (three layers) and
    up to tens of bed bounces. And one bounce off the slope turns a ray launched along the contour out of its vertical
    plane by atan(tan g sin 2 alpha) (bathymetry.out_of_plane_turn, ours, docs/tasks/PROPAGATION_3D.md section 3):
    isovelocity, the first crossing after exactly one bed bounce, within 1e-9 rad."""
    th = math.radians(6.0)
    d0 = 200.0
    xs = d0 / math.tan(th)
    env = bh.OceanEnvironment(**PROFILE)
    tr = o3.trace3d(env, 1000.0, (xs, 0.0, 40.0), [500.0, 1500.0, 3000.0], bathymetry=plane(d0, (math.tan(th), 0.0), (xs, 0.0)),
                    angles=(-40.0, 40.0), n_alpha=41, beta_deg=(45.0, 135.0), n_beta=19, max_bounces=60)
    cr = tr["cross"]
    a, b = tr["alpha"][cr["ray"] // tr["n_beta"]], tr["beta"][cr["ray"] % tr["n_beta"]]
    py0 = np.cos(a) * np.sin(b) / tr["c_source"]
    py = cr["t"][:, 1] / cr["c"]
    assert len(py) > 1000 and cr["nb"].max() >= 10
    assert np.max(np.abs(py / py0 - 1.0)) < 1e-9
    env_iso = bh.OceanEnvironment(depth=d0, sound_speed=1500.0, bottom_speed=1700.0, bottom_density=1.8, bottom_attenuation=0.5)
    alphas = np.array([5.0, 10.0, 20.0])
    tr = o3.trace3d(env_iso, 1000.0, (xs, 0.0, 40.0), [2500.0], bathymetry=plane(d0, (math.tan(th), 0.0), (xs, 0.0)),
                    n_alpha=alphas, n_beta=[90.0], max_crossings=1)
    cr = tr["cross"]
    one = (cr["nb"] == 1) & (cr["ns"] == 0)
    assert one.sum() >= 1
    for k in np.flatnonzero(one):
        g = math.radians(alphas[cr["ray"][k]])
        turn = math.pi / 2 - math.atan2(cr["t"][k, 1], cr["t"][k, 0])          # towards north (+x): the deeper side
        assert abs(turn - abs(float(out_of_plane_turn(math.tan(th), g)))) < 1e-9, (turn, g)


# --- (c) a horizontal gradient ---------------------------------------------------------------------------------------

def _circle_ray(c0, gvec, t0, s):
    """Position on the ray launched from the origin along unit t0 in c = c0 + gvec . x, after arclength s: a circle arc
    of radius c0 / (|g| cos theta0) bending towards lower speed (ours; the circular rays of a constant gradient, JKPS
    ch. 3, via secondary)."""
    gn = np.linalg.norm(gvec)
    gh = gvec / gn
    perp = gh - np.dot(gh, t0) * t0
    cos0 = np.linalg.norm(perp)
    e2 = -perp / cos0
    rho = c0 / (gn * cos0)
    return np.sin(s / rho) * rho * t0 + rho * (1.0 - np.cos(s / rho)) * e2


def _circle_tau(c0, gvec, t0, s, n=400):
    x, w = np.polynomial.legendre.leggauss(n)
    ss = 0.5 * s * (x + 1.0)
    pos = np.array([_circle_ray(c0, gvec, t0, v) for v in ss])
    return 0.5 * s * float(np.sum(w / (c0 + pos @ gvec)))


def test_horizontal_gradient_rays_are_circle_arcs():
    """(c) c = 1500 + 0.05 x (m/s, x north, across the bearings east; 3-D water with no depth gradient, deep so that nothing reflects): every
    crossing of every ray against the closed-form circle of its launch direction at the same range: position within
    1e-6 m, delay (Gauss-Legendre along the arc) within 1e-9 s, the tube J against the finite difference of the closed
    form in the launch angles within 1e-5 relative. Eigenrays at receivers 1 to 3 km out against the closed form's
    two-point travel time, (1 / |g|) acosh(1 + |g|^2 |x_r - x_s|^2 / (2 c_s c_r)) (Cerveny 2001 for constant-gradient
    media: via secondary; held here to 1e-12 s against the arc quadrature, so ours too) within 1e-7 s. The eigenrays
    are launched north of their bearing and arrive heading south of it (they bend towards lower speed). Measured (ours): position 2e-10 m, delay 4e-13 s,
    J 4e-7, eigenray delay 3e-9 s."""
    c0, gx = 1500.0, 0.05
    gvec = np.array([gx, 0.0, 0.0])
    env = bh.OceanEnvironment(depth=6000.0, sound_speed=c0, bottom_speed=1700.0, bottom_density=1.8, bottom_attenuation=0.5)
    zs = 3000.0
    rr = np.array([1000.0, 2000.0, 3000.0])
    tr = o3.trace3d(env, 1000.0, (0.0, 0.0, zs), rr, angles=(-4.0, 4.0), n_alpha=np.linspace(-4, 4, 17),
                    beta_deg=(70.0, 110.0), n_beta=41, ssp_gradient=(gx, 0.0), step=50.0)
    cr = tr["cross"]
    assert len(cr["ray"]) > 1000 and cr["nb"].max() == 0 and cr["ns"].max() == 0
    worst = np.zeros(3)
    rng = np.random.default_rng(1)
    for k in rng.choice(len(cr["ray"]), 60, replace=False):
        a, b = tr["alpha"][cr["ray"][k] // tr["n_beta"]], tr["beta"][cr["ray"][k] % tr["n_beta"]]

        def t0_of(a_, b_):
            return np.array([math.cos(a_) * math.cos(b_), math.cos(a_) * math.sin(b_), math.sin(a_)])
        R = rr[cr["ir"][k]]
        lo, hi = 0.5 * R, 2.0 * R
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            p = _circle_ray(c0, gvec, t0_of(a, b), mid)
            lo, hi = (mid, hi) if math.hypot(p[0], p[1]) < R else (lo, mid)
        s = 0.5 * (lo + hi)
        p = _circle_ray(c0, gvec, t0_of(a, b), s) + [0.0, 0.0, zs]
        tau = _circle_tau(c0, gvec, t0_of(a, b), s)
        h = 1e-6
        dxa = (_circle_ray(c0, gvec, t0_of(a + h, b), s) - _circle_ray(c0, gvec, t0_of(a - h, b), s)) / (2 * h)
        dxb = (_circle_ray(c0, gvec, t0_of(a, b + h), s) - _circle_ray(c0, gvec, t0_of(a, b - h), s)) / (2 * h)
        t_end = cr["t"][k]
        J = float(np.dot(t_end, np.cross(dxb, dxa)))
        worst = np.maximum(worst, [np.linalg.norm(p - [cr["x"][k], cr["y"][k], cr["z"][k]]), abs(tau - cr["tau"][k]),
                                   abs(cr["J"][k] / J - 1.0)])
    assert worst[0] < 1e-6 and worst[1] < 1e-9 and worst[2] < 1e-5, worst
    a3 = o3.arrivals3d(tr, [88.0, 90.0, 92.0], [2950.0, 3000.0, 3040.0])
    n = 0
    for (ib, iz, ir) in a3.keys():
        key = (ib, iz, ir)
        if len(a3.delay[key]) == 0:
            continue
        brg = math.radians([88.0, 90.0, 92.0][ib])
        xr = np.array([rr[ir] * math.cos(brg), rr[ir] * math.sin(brg), [2950.0, 3000.0, 3040.0][iz]])
        cr_ = c0 + gx * xr[0]
        d2 = (xr[0]) ** 2 + xr[1] ** 2 + (xr[2] - zs) ** 2
        t_ex = math.acosh(1.0 + gx * gx * d2 / (2.0 * c0 * cr_)) / gx
        assert len(a3.delay[key]) == 1
        assert abs(a3.delay[key][0] - t_ex) < 1e-7, (key, a3.delay[key][0] - t_ex)
        assert a3.receiver_azim[key][0] > brg > a3.source_azim[key][0]      # bent towards lower speed (south)
        n += 1
    assert n >= 20
    # the closed-form travel time against the arc quadrature (so the formula is checked here, not taken on trust)
    t0v = np.array([math.sin(0.2), math.cos(0.3) * math.cos(0.2), math.sin(0.3) * math.cos(0.2)])
    s = 2500.0
    p = _circle_ray(c0, gvec, t0v, s)
    t_ex = math.acosh(1.0 + gx * gx * float(p @ p) / (2.0 * c0 * (c0 + gx * p[0]))) / gx
    assert abs(t_ex - _circle_tau(c0, gvec, t0v, s)) < 1e-12


# --- the provider ----------------------------------------------------------------------------------------------------

def _prop(paths="own3d", **kw):
    p = {"environment": {"depth": 100.0, "sound_speed": 1500.0, "bottom_speed": 1700.0, "bottom_density": 1.8,
                         "bottom_attenuation": 0.5},
         "frequency": 2000.0, "max_range": 2000.0, "range_step": 20.0, "depth_step": 4.0, "paths": paths}
    p.update(kw)
    return p


def test_provider_keys_and_paths():
    """`paths: own3d` is opt-in (Bellhop3D stays the tier's default); Bellhop3D-only keys are refused under own3d and
    own3d keys under bellhop3d; an unknown key is refused with the nearest."""
    from gpusonar.sim.bellhop3d import Bellhop3DProvider
    from gpusonar.sim.propagation import make_provider
    p = make_provider("eigenray3d", 1500.0, {k: v for k, v in _prop().items() if k != "paths"})
    assert type(p) is Bellhop3DProvider and p._eigenray_label() == "bellhop3d"
    p = make_provider("eigenray3d", 1500.0, _prop())
    assert isinstance(p, o3.OwnRays3DProvider) and p._eigenray_label() in ("own3d_numpy", "own3d_cpp") and p.tier == "eigenray3d"
    with pytest.raises(ValueError, match=r"propagation\.n_beta is a key of Bellhop3D's run"):
        make_provider("eigenray3d", 1500.0, _prop(n_beta=181))
    with pytest.raises(ValueError, match=r"propagation\.own3d_beta is a key of `paths: own3d`"):
        make_provider("eigenray3d", 1500.0, _prop(paths="bellhop3d", own3d_beta=61))
    with pytest.raises(ValueError, match=r"did you mean 'own3d'"):
        make_provider("eigenray3d", 1500.0, _prop(paths="own_3d"))
    with pytest.raises(ValueError, match=r"propagation\.own3d_alpah: unknown key for fidelity eigenray3d; did you mean 'own3d_alpha'"):
        make_provider("eigenray3d", 1500.0, _prop(own3d_alpah=61))


def test_provider_eigenrays_over_a_level_bed_against_the_images():
    """The provider end to end (its nodes, arrival floor and first-order delay correction from Bellhop3DProvider): a
    level isovelocity bed, points on nodes 1 to 1.6 km out on three bearings: every arrival it keeps lies on an image
    delay within 5e-6 s (measured 1.1e-6 s at this coarse 121 x 31 fan; off the nodes the correction from a node to its point is first order, as Bellhop3D's), the direct path's amplitude is 1 / R within 0.1 dB and
    its launch vector points at the point within 1e-6."""
    from gpusonar.sim.propagation import make_provider
    p = make_provider("eigenray3d", 1500.0, _prop(own3d_alpha=121, own3d_beta=31, azimuth_span=20.0))
    src = np.array([0.0, 0.0, 30.0])
    b = math.radians(150.0)
    pts = np.array([[1001.0, 0.0, 50.0], [0.0, 1501.0, 70.0], [1561.0 * math.cos(b), 1561.0 * math.sin(b), 22.0]])   # on nodes
    es = p.eigenrays(src, pts)
    assert p.runs and p.runs[-1]["program"] == "own3d"
    for i, x in enumerate(pts):
        r = math.hypot(x[0] - src[0], x[1] - src[1])
        delays = np.array([math.hypot(r, x[2] - zi) / 1500.0 for m in range(-4, 5)
                           for zi in (2 * m * 100.0 + src[2], 2 * m * 100.0 - src[2])])
        valid = es.valid[i]
        assert valid.sum() >= 6
        for t in es.delay[i][valid]:
            assert np.min(np.abs(delays - t)) < 5e-6
        R0 = float(np.linalg.norm(x - src))
        k = int(np.argmin(np.where(valid, np.abs(es.delay[i] - R0 / 1500.0), np.inf)))
        assert abs(20 * math.log10(abs(es.amplitude[i][k]) * R0)) < 0.1
        assert abs(float(np.dot(es.launch[i][k], (x - src) / R0)) - 1.0) < 1e-6


# --- N x 2-D mode, the 3-D sound-speed field, transmission loss (the owner, 2026-12-08: the features of Bellhop3D) ---

def test_nx2d_mode_reduces_to_the_2d_tracer_on_every_bearing():
    """`mode="nx2d"`: each ray stays in the vertical plane of its bearing and reflects off that plane's profile of the
    3-D bed (the in-plane part of the bed's normal), so on every bearing it is the 2-D tracer over that bearing's
    profile. Over the 6 degree slope of the wedge test, with the three-layer profile, on bearings 80 (shoaling), 90
    (along the contour: a level profile) and 100 degrees, at 2 ranges and 3 depths, against sim/own_rays.py
    (`construction="pair"`, `tube="pair"`) over the profile written as two points. Measured (ours): the same arrival
    set (every bounce history, every delay), level within 0.02 dB, delay within 1e-8 s; the rays stay in their plane to
    4e-10 rad. Bounds: none missed either way, 0.05 dB, 3e-6 s, 1e-8 rad."""
    th = math.radians(6.0)
    d0 = 200.0
    xs = d0 / math.tan(th)
    bed = plane(d0, (math.tan(th), 0.0), (xs, 0.0))
    env = bh.OceanEnvironment(**PROFILE)
    rr, rd = np.array([1000.0, 3000.0]), np.array([25.0, 77.0, 150.0])
    for b in (80.0, 90.0, 100.0):
        tr = o3.trace3d(env, 2000.0, (xs, 0.0, 40.0), rr, bathymetry=bed, angles=(-30.0, 30.0), n_alpha=241, n_beta=[b],
                        mode="nx2d")
        a3 = o3.arrivals3d(tr, [b], rd)
        r = np.array([0.0, 3500.0])
        dd = bed.depth(xs + r * math.cos(math.radians(b)), r * math.sin(math.radians(b)))
        kw = dict(PROFILE, depth=float(max(dd.max(), d0)), bathymetry=np.c_[r, dd].tolist())
        a2 = orr.arrivals(bh.OceanEnvironment(**kw), 2000.0, 40.0, rd, rr, 241, (-30.0, 30.0), construction="pair", tube="pair")
        worst, inc, n, miss = _compare(a2, a3, rd, rr, floor=0.0)
        n3 = sum(len(a3.delay[k]) for k in a3.keys())
        assert miss == 0 and n == n3, (b, miss, n, n3)
        assert worst[0] < 0.05 and worst[2] < 3e-6, (b, worst)
        az = np.concatenate([a3.receiver_azim[k] for k in a3.keys()])
        assert np.all(np.abs(az - math.radians(b)) < 1e-8)


def test_sound_speed_grid_reduces_to_the_profile_and_to_the_circle_arcs():
    """`ssp_grid` (GridMedium3D: trilinear bricks, Bellhop3D's hexahedral 'H' interpolation as its user guide
    describes it): (1) a grid that holds the three-layer profile on every (x, y) node gives the profile tracer's
    arrivals exactly (measured 4e-13 relative; bound 1e-9) although its rays cross the bricks' x and y faces; (2) a grid
    that holds c = 1500 + 0.05 x (trilinear reproduces a linear field) gives the closed-form travel times of the
    constant-gradient test within 1e-7 s, on rays that cross x faces every 1 km."""
    env = bh.OceanEnvironment(**PROFILE)
    rr, rd = np.array([1000.0, 3000.0]), np.array([25.0, 77.0, 150.0])
    xg, yg = np.array([-5000.0, -1000.0, 2000.0, 5000.0]), np.array([-4000.0, 0.0, 4000.0])
    zg, cz = np.array(PROFILE["ssp_depth"]), np.array(PROFILE["ssp_speed"])
    grid = {"x": xg, "y": yg, "z": zg, "c": np.broadcast_to(cz, (len(xg), len(yg), len(zg))).copy()}
    kw = dict(angles=(-30.0, 30.0), n_alpha=121, beta_deg=(80.0, 100.0), n_beta=5)
    ap = o3.arrivals3d(o3.trace3d(env, 2000.0, (0.0, 0.0, 40.0), rr, **kw), [90.0, 93.0], rd)
    ag = o3.arrivals3d(o3.trace3d(env, 2000.0, (0.0, 0.0, 40.0), rr, ssp_grid=grid, **kw), [90.0, 93.0], rd)
    for k in ap.keys():
        assert len(ap.delay[k]) == len(ag.delay[k])
        o1, o2 = np.argsort(ap.delay[k]), np.argsort(ag.delay[k])
        assert np.allclose(ag.delay[k][o2], ap.delay[k][o1], rtol=1e-9, atol=0)
        assert np.allclose(np.abs(ag.amplitude[k][o2]), np.abs(ap.amplitude[k][o1]), rtol=1e-9, atol=0)
    c0, gx = 1500.0, 0.05
    xg = np.arange(-4000.0, 4001.0, 1000.0)
    lin = {"x": xg, "y": np.array([-5000.0, 5000.0]), "z": np.array([0.0, 6000.0]),
           "c": np.broadcast_to((c0 + gx * xg)[:, None, None], (len(xg), 2, 2)).copy()}
    env_d = bh.OceanEnvironment(depth=6000.0, sound_speed=c0, bottom_speed=1700.0, bottom_density=1.8, bottom_attenuation=0.5)
    zs = 3000.0
    tr = o3.trace3d(env_d, 1000.0, (0.0, 0.0, zs), [1000.0, 3000.0], angles=(-4.0, 4.0), n_alpha=np.linspace(-4, 4, 17),
                    beta_deg=(70.0, 110.0), n_beta=41, ssp_grid=lin, step=50.0)
    a3 = o3.arrivals3d(tr, [88.0, 92.0], [2950.0, 3040.0])
    n = 0
    for (ib, iz, ir) in a3.keys():
        key = (ib, iz, ir)
        brg = math.radians([88.0, 92.0][ib])
        R = [1000.0, 3000.0][ir]
        xr = np.array([R * math.cos(brg), R * math.sin(brg), [2950.0, 3040.0][iz]])
        d2 = xr[0] ** 2 + xr[1] ** 2 + (xr[2] - zs) ** 2
        t_ex = math.acosh(1.0 + gx * gx * d2 / (2.0 * c0 * (c0 + gx * xr[0]))) / gx
        assert len(a3.delay[key]) == 1 and abs(a3.delay[key][0] - t_ex) < 1e-7, (key, a3.delay[key] - t_ex)
        n += 1
    assert n == 8


def test_transmission_loss_against_the_images_and_one_provider_gives_both_modes():
    """TL on a bearing x depth x range grid (Bellhop3D's 'C' and 'I' run types): isovelocity water 100 m deep with
    pressure-release surface and bed (exact image sum), 4 bearings x 4 depths x 5 ranges, paths leaving the source
    within 60 degrees of horizontal on both sides (steeper ones bounce so often that neighbouring rays of a 481-ray fan
    differ in bounce count at 1.2 km: the fan's limit, not the field's): the incoherent field within 0.1 dB of the
    image sum's, the coherent field within 0.05 of the incoherent level in |p - p_exact| / p_inc. Measured (ours):
    see the assertion message. The provider's `transmission_loss` in "3d" and "nx2d" over a level bed
    agree within 0.01 dB (nothing varies across the bearing)."""
    from gpusonar.sim.propagation import make_provider
    env = bh.OceanEnvironment(depth=100.0, sound_speed=1500.0, bottom_speed=1700.0, bottom_density=1.8, bottom_attenuation=0.5)
    f, zs = 1000.0, 30.0
    rr, rd, brg = np.array([300.0, 700.0, 1200.0, 1800.0, 2500.0]), np.array([10.0, 37.0, 61.0, 88.0]), [0.0, 45.0, 90.0, 135.0]
    tr = o3.trace3d(env, f, (0.0, 0.0, zs), rr, angles=(-80.0, 80.0), n_alpha=481, beta_deg=(-20.0, 160.0), n_beta=91,
                    bottom=lambda g: -np.ones(np.shape(g), complex))
    arr = o3.arrivals3d(tr, brg, rd)
    for key in arr.keys():                                    # keep paths within 60 degrees at the source
        keep = np.abs(arr.source_decl[key]) <= math.radians(60.0)
        arr.amplitude[key], arr.delay[key] = arr.amplitude[key][keep], arr.delay[key][keep]
    pc, pi = o3.field(arr, "C"), o3.field(arr, "I")
    worst_i, worst_c = 0.0, 0.0
    for ib in range(len(brg)):
        for iz, zr in enumerate(rd):
            for ir, r in enumerate(rr):
                # the exact image sum with both boundaries pressure release: the image at 2 m D + zs carries +1, at
                # 2 m D - zs -1 (an odd number of reflections)
                ex, inc = 0j, 0.0
                for m in range(-30, 31):
                    for zi, sg in ((2 * m * 100.0 + zs, 1.0), (2 * m * 100.0 - zs, -1.0)):
                        R = math.hypot(r, zr - zi)
                        if math.degrees(math.atan2(abs(zr - zi), r)) > 60.0:
                            continue
                        ex += sg * np.exp(-2j * math.pi * f * R / 1500.0) / R
                        inc += 1.0 / R ** 2
                worst_i = max(worst_i, abs(20 * math.log10(pi[ib, iz, ir] / math.sqrt(inc))))
                worst_c = max(worst_c, abs(pc[ib, iz, ir] - abs(ex)) / math.sqrt(inc))
    assert worst_i < 0.1 and worst_c < 0.05, (worst_i, worst_c)
    p = make_provider("eigenray3d", 1500.0, _prop(own3d_alpha=241, own3d_beta=61, azimuth_span=30.0))
    tl3 = p.transmission_loss((0.0, 0.0, 30.0), [10.0, 12.0], [20.0, 50.0], [500.0, 1500.0], kind="I")
    tl2 = p.transmission_loss((0.0, 0.0, 30.0), [10.0, 12.0], [20.0, 50.0], [500.0, 1500.0], kind="I", mode="nx2d")
    assert np.all(np.isfinite(tl3)) and np.max(np.abs(tl3 - tl2)) < 0.01, np.max(np.abs(tl3 - tl2))


@pytest.fixture(scope="module")
def waveguide_fan():
    env = bh.OceanEnvironment(depth=100.0, sound_speed=1500.0, bottom_speed=1700.0, bottom_density=1.8, bottom_attenuation=0.5)
    rr = np.array([300.0, 700.0, 1200.0, 2500.0])
    return rr, o3.trace3d(env, 1000.0, (0.0, 0.0, 30.0), rr, angles=(-80.0, 80.0), n_alpha=481, beta_deg=(-20.0, 60.0),
                          n_beta=161, bottom=lambda g: -np.ones(np.shape(g), complex))


@pytest.mark.parametrize("construction, bound_i, bound_c", [("triangle", 0.02, 0.01), ("hat", 0.03, 0.01),
                                                           ("gaussian", 1.0, 0.35)])
def test_beam_constructions_against_the_images(waveguide_fan, construction, bound_i, bound_c):
    """The three constructions of the field from one fan (Porter (2019), J. Acoust. Soc. Am. 146, 2016-2029, section
    III.C: geometric hat beams, eqs. (56)-(58), and geometric Gaussian beams, eqs. (61)-(62), "confirmed"; triangles:
    ours) in isovelocity water 100 m deep with pressure-release surface and bed, 2 bearings x 4 depths x 4 ranges,
    paths within 60 degrees at the source, against the exact image sum. Measured (ours, 481 x 161 rays): triangle and
    hat within 0.011 dB incoherent and 0.003 coherent (|p - p_exact| / p_inc); Gaussian within 0.06 dB and 0.03 from
    700 m out, 0.75 dB and 0.27 at 300 m (three water depths: its beams reach across the boundaries further than the
    boundary images it is given). In free space (deep water, 1 km) the Gaussian sum is within 0.002 dB of 1 / R."""
    f, zs = 1000.0, 30.0
    rr, tr = waveguide_fan
    rd, brg = np.array([10.0, 37.0, 61.0, 88.0]), [0.0, 33.0]
    arr = o3.arrivals3d(tr, brg, rd, construction=construction)
    for key in arr.keys():
        keep = np.abs(arr.source_decl[key]) <= math.radians(60.0)
        arr.amplitude[key], arr.delay[key] = arr.amplitude[key][keep], arr.delay[key][keep]
    pc, pi = o3.field(arr, "C"), o3.field(arr, "I")
    wi, wc = 0.0, 0.0
    for ib in range(len(brg)):
        for iz, zr in enumerate(rd):
            for ir, r in enumerate(rr):
                ex, inc = 0j, 0.0
                for m in range(-30, 31):
                    for zi, sg in ((2 * m * 100.0 + zs, 1.0), (2 * m * 100.0 - zs, -1.0)):
                        R = math.hypot(r, zr - zi)
                        if math.degrees(math.atan2(abs(zr - zi), r)) > 60.0:
                            continue
                        ex += sg * np.exp(-2j * math.pi * f * R / 1500.0) / R
                        inc += 1.0 / R ** 2
                wi = max(wi, abs(20 * math.log10(pi[ib, iz, ir] / math.sqrt(inc))))
                wc = max(wc, abs(pc[ib, iz, ir] - abs(ex)) / math.sqrt(inc))
    assert wi < bound_i and wc < bound_c, (construction, wi, wc)


def _buckingham_I(mu, r, rp, z, k, n=20001):
    """Buckingham (1987), J. Acoust. Soc. Am. 82 (1), 198-210, eq. (30) with the perfect wedge's R0 (eqs. (31a, b)):
    the mode coefficient I_mu(r, r', z) = (1 / 2 pi R0) int_{-pi}^{pi} cos(mu s) exp(-j k R0 (1 - 2 a cos s)^(1/2)) /
    (1 - 2 a cos s)^(1/2) ds, R0 = (r^2 + r'^2 + z^2)^(1/2), a = r r' / R0^2 ("confirmed", p. 202; exact for wedge
    angles pi / N, p. 202). Its time convention exp(+j omega t) is the suite's. Periodic trapezoid rule (ours)."""
    s = np.linspace(-math.pi, math.pi, n)[:-1]
    R0 = math.sqrt(r * r + rp * rp + z * z)
    D = R0 * np.sqrt(1.0 - 2.0 * (r * rp / R0 ** 2) * np.cos(s))
    return complex(np.sum(np.cos(mu * s) * np.exp(-1j * k * D) / D) / (n - 1))


def test_perfect_wedge_mode_coefficients_against_buckingham():
    """(b) The perfect wedge of Buckingham (1987) (pressure-release surface and bed, wedge angle pi / 6, k = 0.1 /m,
    source at r' = 600 m from the apex at angular depth theta0 / 3; receivers on the arc r = 300 m about the apex at
    16 angular depths, 2 km along the apex): the field our tracer makes is projected on the wedge's modes sin(mu
    theta), mu = m pi / theta0, by the finite sine transform of his eq. (5a), and his eq. (28) turns that into the mode
    coefficient I_mu, against his eq. (30) evaluated here. First the reading is checked: the image sum (exact for pi / N)
    projected the same way equals eq. (30) within 1e-6 relative (measured 2e-9) for modes 1 and 2. Then the tracer
    (181 x 121 rays, 89 degrees of declination): mode 1 within 2 %; mode 2, past the edge of its across-slope shadow
    (Buckingham eq. (37b): z_s = 1342 m here; at 2 km eq. (30) gives 4 % of its peak), under a tenth of its peak
    (measured 8 %: the tracer's floor in a mode's shadow; the sweep's finer fan gave 6 % of the exact there). A sweep of z from 0.5 to 3.5 km (docs/tasks/OWN_RAYS_3D.md section 4.2) holds mode 1 within
    4 % from 1 km out and shows mode 2 falling into its shadow; the tracer's floor there is 2 to 3 % of the mode's
    peak."""
    n_w = 6
    th0 = math.pi / n_w
    c, k = 1500.0, 0.1
    f = k * c / (2.0 * math.pi)
    rp, thp, r, zc = 600.0, th0 / 3.0, 300.0, 2000.0
    xs, zs = rp * math.cos(thp), rp * math.sin(thp)
    thj = (np.arange(16) + 0.5) * th0 / 16.0
    pts = np.c_[r * np.cos(thj), np.full(16, zc), r * np.sin(thj)]
    dx, dy = pts[:, 0] - xs, pts[:, 1]
    R, B = np.hypot(dx, dy), np.degrees(np.arctan2(dy, dx))
    Rs = np.sort(R)

    def images(x, y, z):
        p = 0j
        for m in range(n_w):
            for sg in (1, -1):
                psi = sg * thp + 2 * m * th0
                D = math.sqrt((x - rp * math.cos(psi)) ** 2 + y ** 2 + (z - rp * math.sin(psi)) ** 2)
                p += sg * np.exp(-1j * k * D) / D
        return p
    env = bh.OceanEnvironment(depth=zs * 3.0, sound_speed=c, bottom_speed=1700.0, bottom_density=1.8, bottom_attenuation=0.5)
    tr = o3.trace3d(env, f, (xs, 0.0, zs), Rs, bathymetry=plane(0.0, (math.tan(th0), 0.0), (0.0, 0.0)),
                    angles=(-89.0, 89.0), n_alpha=181, beta_deg=(60.0, 130.0), n_beta=121,
                    bottom=lambda g: -np.ones(np.shape(g), complex), max_bounces=60)
    p_tr = []
    for i in range(16):
        ir = int(np.searchsorted(Rs, R[i]))
        a = o3.arrivals3d(tr, [B[i]], [pts[i, 2]])
        p_tr.append(np.sum(a.amplitude[(0, 0, ir)] * np.exp(-2j * math.pi * f * a.delay[(0, 0, ir)])))
    p_tr = np.array(p_tr)
    p_im = np.array([images(*pts[i]) for i in range(16)])
    for m in (1, 2):
        mu = m * math.pi / th0
        proj = lambda p: 2.0 / math.sin(mu * thp) * np.sum(p * np.sin(mu * thj)) * (th0 / 16.0) / (4.0 * math.pi)  # noqa: E731
        ex = _buckingham_I(mu, r, rp, zc, k)
        assert abs(abs(proj(p_im)) / abs(ex) - 1.0) < 1e-6, (m, proj(p_im), ex)
        if m == 1:
            assert abs(abs(proj(p_tr)) / abs(ex) - 1.0) < 0.02, (m, abs(proj(p_tr)), abs(ex))
        else:                       # in its shadow: under a tenth of its own peak (eq. (30) at z = 1 km)
            assert abs(proj(p_tr)) < 0.1 * abs(_buckingham_I(mu, r, rp, 1000.0, k)), (m, abs(proj(p_tr)))


def test_provider_construction_and_source_pattern_keys():
    """`own3d_construction` reaches the arrivals (hat and Gaussian beams give the direct path's 1 / R within 0.05 dB on a
    level bed), and `own3d_source_pattern` scales each arrival by its launch declination's level (a pattern of -6 dB
    everywhere lowers every arrival by 6 dB exactly); bad values are refused."""
    from gpusonar.sim.propagation import make_provider
    src = np.array([0.0, 0.0, 30.0])
    pt = np.array([[1001.0, 0.0, 50.0]])
    R0 = float(np.linalg.norm(pt[0] - src))
    base = make_provider("eigenray3d", 1500.0, _prop(own3d_alpha=121, own3d_beta=31, azimuth_span=20.0)).eigenrays(src, pt)
    for con in ("hat", "gaussian"):
        es = make_provider("eigenray3d", 1500.0, _prop(own3d_alpha=121, own3d_beta=31, azimuth_span=20.0,
                                                       own3d_construction=con)).eigenrays(src, pt)
        k = int(np.argmin(np.where(es.valid[0], np.abs(es.delay[0] - R0 / 1500.0), np.inf)))
        assert abs(20 * math.log10(abs(es.amplitude[0][k]) * R0)) < 0.05, con
    sp = make_provider("eigenray3d", 1500.0, _prop(own3d_alpha=121, own3d_beta=31, azimuth_span=20.0,
                                                   own3d_source_pattern={"angles_deg": [-90.0, 90.0], "levels_db": [-6.0, -6.0]}))
    es = sp.eigenrays(src, pt)
    v = base.valid[0]
    assert np.allclose(np.abs(es.amplitude[0][v]), np.abs(base.amplitude[0][v]) * 10 ** (-6 / 20), rtol=1e-12)
    with pytest.raises(ValueError, match="own3d_construction"):
        make_provider("eigenray3d", 1500.0, _prop(own3d_construction="cone"))
    with pytest.raises(ValueError, match="own3d_source_pattern"):
        make_provider("eigenray3d", 1500.0, _prop(own3d_source_pattern=[1, 2]))


def _cpp_or_skip():
    from gpusonar.sim import engine as _engine
    if not getattr(_engine, "HAVE_CPP", False) or not hasattr(_engine.core, "sim_own_rays3d_trace"):
        pytest.skip("the C++ engine (sim_own_rays3d_trace) is not built in this module")


@pytest.mark.parametrize("case", ["profile_level", "seamount", "grid_gradient", "nx2d_wedge", "ridge", "surface_patches"])
def test_cpp_engine_equals_numpy(case):
    """The C++ engine (libs/sim/src/own_rays3d.cpp, OpenMP over the fan) against the NumPy one, crossing by crossing
    (keyed by ray, range and crossing number): the same crossings, positions, delays, directions, paraxial rays, tube,
    bounce and caustic counts and coefficients within 1e-9 relative (1e-6 m in position; measured: see the message),
    and the arrivals made from them the same."""
    _cpp_or_skip()
    from gpusonar.sim.bathymetry import ridge, seamount
    env = bh.OceanEnvironment(**PROFILE)
    kw = dict(angles=(-30.0, 30.0), n_alpha=41, beta_deg=(70.0, 110.0), n_beta=21)
    src, rr, bed, extra = (0.0, 0.0, 40.0), np.array([800.0, 2500.0]), None, {}
    if case == "seamount":
        bed = seamount(200.0, 140.0, (300.0, 1500.0), 500.0)
    elif case == "ridge":
        bed = ridge(200.0, 90.0, (0.0, 1500.0), 45.0, 300.0)
    elif case == "grid_gradient":
        xg = np.array([-3000.0, 0.0, 3000.0])
        yg = np.array([-1000.0, 1500.0, 4000.0])
        zg = np.array([0.0, 60.0, 210.0])
        c = 1500.0 + 0.004 * xg[:, None, None] - 0.002 * yg[None, :, None] + 0.05 * zg[None, None, :]
        extra = {"ssp_grid": {"x": xg, "y": yg, "z": zg, "c": c}}
    elif case == "surface_patches":
        # a swell-like ridge of the surface (its crest 1 m deep, 4 m elsewhere), a surface table, two bottom types
        bed = seamount(200.0, 60.0, (0.0, 1800.0), 400.0)
        extra = {"altimetry": ridge(4.0, 3.0, (0.0, 0.0), 0.0, 60.0),
                 "surface_reflection": {"grazing_deg": [0.0, 30.0, 90.0], "magnitude": [0.9, 0.7, 0.5],
                                        "phase_deg": [180.0, 170.0, 160.0]},
                 "bottom_patches": {"x": [-500.0, 500.0], "y": [0.0, 3000.0], "index": [[0, 1], [1, 0]],
                                    "bottoms": [{"speed": 1550.0, "density": 1.5, "attenuation": 1.0},
                                                {"speed": 1900.0, "density": 2.0, "attenuation": 0.3}]}}
    elif case == "nx2d_wedge":
        th = math.radians(6.0)
        xs = 200.0 / math.tan(th)
        bed = plane(200.0, (math.tan(th), 0.0), (xs, 0.0))
        src = (xs, 0.0, 40.0)
        extra = {"mode": "nx2d", "n_beta": [80.0, 90.0, 100.0]}
        kw.pop("beta_deg")
        kw.pop("n_beta")
    a = o3.trace3d(env, 2000.0, src, rr, bathymetry=bed, **kw, **extra)
    b = o3.trace3d(env, 2000.0, src, rr, bathymetry=bed, engine="cpp", **kw, **extra)
    ca, cb = a["cross"], b["cross"]
    ka = (ca["ray"] * len(rr) + ca["ir"]) * 8 + ca["m"]
    kb = (cb["ray"] * len(rr) + cb["ir"]) * 8 + cb["m"]
    oa, ob = np.argsort(ka), np.argsort(kb)
    assert len(ka) > 200 and np.array_equal(ka[oa], kb[ob])
    worst = {}
    for name in ("x", "y", "z", "tau", "c", "J", "t", "dxa", "dxb", "dpa", "dpb", "gu", "refl", "last_coef"):
        va, vb = np.asarray(ca[name])[oa], np.asarray(cb[name])[ob]
        scale = np.maximum(np.abs(va), 1.0 if name in ("x", "y", "z") else 1e-300)
        worst[name] = float(np.max(np.abs(va - vb) / np.maximum(scale, np.abs(va).max() * 1e-6)))
    for name in ("ns", "nb", "nc", "last_kind"):
        assert np.array_equal(np.asarray(ca[name])[oa], np.asarray(cb[name])[ob]), name
    assert max(worst.values()) < 1e-9, worst
    brg = [90.0] if case == "nx2d_wedge" else [88.0, 93.0]
    if case == "nx2d_wedge":
        brg = [80.0, 90.0, 100.0]
    fa, fb = o3.field(o3.arrivals3d(a, brg, [30.0, 120.0]), "C"), o3.field(o3.arrivals3d(b, brg, [30.0, 120.0]), "C")
    assert np.allclose(fa, fb, rtol=1e-8, atol=0.0)


# --- a shaped surface, a surface reflection table, bottom types per (x, y) (Bellhop3D's rows, the owner 2026-12-08) ---

def test_tilted_surface_over_a_level_bed_against_the_images():
    """`altimetry`: a sea surface sloping 6 degrees (a plane, its depth growing to the south) over a level pressure-
    release bed 200 m deep is the ideal wedge of the image test turned upside down (apex where the surface meets the
    bed): every image path with up to 4 reflections, at 2 bearings x 2 depths x 2 ranges along the slope, against the
    images (surface and bed counts swap). Measured (ours): see the wedge test; bounds 1e-6 s, 0.25 dB, 0.5 deg."""
    th = math.radians(6.0)
    xa = -200.0 / math.tan(th)              # the apex: the surface reaches the bed's depth there
    env = bh.OceanEnvironment(depth=200.0, sound_speed=1500.0, bottom_speed=1700.0, bottom_density=1.8, bottom_attenuation=0.5)
    alt = plane(0.0, (-math.tan(th), 0.0), (0.0, 0.0))          # depth of the surface: 0 at x = 0, 200 m at the apex
    zs = 100.0
    rr, brg, rd = np.array([1000.0, 2500.0]), np.array([85.0, 95.0]), np.array([60.0, 160.0])
    tr = o3.trace3d(env, 1000.0, (0.0, 0.0, zs), rr, altimetry=alt, angles=(-60.0, 60.0), n_alpha=121,
                    beta_deg=(30.0, 150.0), n_beta=121, bottom=lambda g: -np.ones(np.shape(g), complex), max_bounces=40)
    a3 = o3.arrivals3d(tr, brg, rd)
    worst, n, miss = np.zeros(3), 0, []
    for ib, b in enumerate(brg):
        for iz, zr in enumerate(rd):
            for ir, R in enumerate(rr):
                x, y = R * math.cos(math.radians(b)), R * math.sin(math.radians(b))
                # primed frame: apex at the origin, x' away from it, z' height above the bed
                xs_p, zs_p, xr_p, zr_p = 0.0 - xa, 200.0 - zs, x - xa, 200.0 - zr
                if zr_p >= xr_p * math.tan(th) or zr <= float(alt.depth(x, y)):
                    continue
                key = (ib, iz, ir)
                for xi, zi, nb_, ns_ in _wedge_images(xs_p, zs_p, xr_p, zr_p):
                    if ns_ + nb_ > 4:
                        continue
                    d = math.sqrt((xr_p - xi) ** 2 + y ** 2 + (zr_p - zi) ** 2)
                    m = (a3.n_surface[key] == ns_) & (a3.n_bottom[key] == nb_)
                    if not m.any():
                        miss.append((key, ns_, nb_))
                        continue
                    j = np.flatnonzero(m)[np.argmin(np.abs(a3.delay[key][m] - d / 1500.0))]
                    a = a3.amplitude[key][j]
                    worst = np.maximum(worst, [abs(a3.delay[key][j] - d / 1500.0), abs(20 * math.log10(abs(a) * d)),
                                               abs(math.degrees(np.angle(a * d * (-1.0) ** (ns_ + nb_))))])
                    n += 1
    assert n > 40 and not miss, (n, miss[:5])
    assert worst[0] < 1e-6 and worst[1] < 0.25 and worst[2] < 0.5, worst


def test_surface_reflection_table_and_bottom_patches():
    """`surface_reflection`: a table of |R| = 0.5, phase 180 deg at every angle scales each arrival of the default run
    (R = -1) by 0.5^ns exactly (1e-12; no ray is dropped for a small coefficient in either run). `bottom_patches`: every node of type 1 gives the run whose environment's bottom is
    type 1 (1e-12); split at x = 0 (north of it a hard bottom, south a soft one), each one-bottom-bounce arrival carries
    the coefficient of the type under its bounce point (the image path's, computed here; measured up to 0.029 dB, near the soft bottom's critical angle, the
    triangle tube's interpolation of a fast-varying coefficient; bound 0.05 dB)."""
    from gpusonar.sim.propagation import rayleigh_reflection
    env = bh.OceanEnvironment(depth=100.0, sound_speed=1500.0, bottom_speed=1700.0, bottom_density=1.8, bottom_attenuation=0.5)
    rr, brg, rd = np.array([700.0, 1500.0]), [0.0, 180.0, 90.0], [30.0, 70.0]
    # one explicit fan for every run (the refined default fan depends on the environment's bottom speed)
    kw = dict(n_alpha=np.linspace(-60.0, 60.0, 121), beta_deg=(-100.0, 280.0), n_beta=191, min_coefficient=1e-30)
    base = o3.arrivals3d(o3.trace3d(env, 1000.0, (0.0, 0.0, 50.0), rr, **kw), brg, rd)
    tab = o3.arrivals3d(o3.trace3d(env, 1000.0, (0.0, 0.0, 50.0), rr, surface_reflection={
        "grazing_deg": [0.0, 90.0], "magnitude": [0.5, 0.5], "phase_deg": [180.0, 180.0]}, **kw), brg, rd)
    for k in base.keys():
        assert np.allclose(tab.amplitude[k], base.amplitude[k] * 0.5 ** base.n_surface[k], rtol=1e-12, atol=0.0)
    hard = {"speed": 1900.0, "density": 2.0, "attenuation": 0.3}
    soft = {"speed": 1550.0, "density": 1.5, "attenuation": 1.0}
    one = {"x": [-3000.0, 3000.0], "y": [-3000.0, 3000.0], "index": [[1, 1], [1, 1]], "bottoms": [soft, hard]}
    pat = o3.arrivals3d(o3.trace3d(env, 1000.0, (0.0, 0.0, 50.0), rr, bottom_patches=one, **kw), brg, rd)
    env_h = bh.OceanEnvironment(depth=100.0, sound_speed=1500.0, bottom_speed=1900.0, bottom_density=2.0, bottom_attenuation=0.3)
    ref = o3.arrivals3d(o3.trace3d(env_h, 1000.0, (0.0, 0.0, 50.0), rr, **kw), brg, rd)
    for k in ref.keys():
        assert np.allclose(pat.amplitude[k], ref.amplitude[k], rtol=1e-12, atol=0.0)
    split = {"x": [-1.0, 1.0], "y": [-5000.0, 5000.0], "index": [[0, 0], [1, 1]], "bottoms": [soft, hard]}
    arr = o3.arrivals3d(o3.trace3d(env, 1000.0, (0.0, 0.0, 50.0), rr, bottom_patches=split, **kw), brg, rd)
    n = 0
    for (ib, iz, ir) in arr.keys():
        key = (ib, iz, ir)
        b = math.radians(brg[ib])
        r, zr = rr[ir], rd[iz]
        m = (arr.n_surface[key] == 0) & (arr.n_bottom[key] == 1)
        if not m.any():
            continue
        # the bottom image at 2 D - zs: the bounce at the fraction (D - zs) / (2 D - zs - zr) of the range
        xb = r * (100.0 - 50.0) / (200.0 - 50.0 - zr) * math.cos(b)
        d = math.hypot(r, 200.0 - 50.0 - zr)
        g = math.atan2(200.0 - 50.0 - zr, r)
        sp = hard if xb > 0.0 else soft
        rb = complex(rayleigh_reflection(np.array([g]), 1500.0, sp["speed"], sp["density"], sp["attenuation"])[0])
        a = arr.amplitude[key][np.flatnonzero(m)][0]
        if abs(math.cos(b)) < 1e-9:
            continue
        assert abs(20 * math.log10(abs(a) * d / abs(rb))) < 0.05, (key, abs(a) * d, abs(rb))
        n += 1
    assert n >= 6


def test_n2_linear_profile_rays_are_parabolas():
    """`ssp_interpolation: N` (1 / c^2 linear in depth between the knots; Bellhop's 'N', confirmed as an option in the
    BELLHOP manual; resampled into 0.5 m c-linear layers, ours): with u^2 = 1/c^2 = a + b z, the slowness along x is
    constant and p_z^2 = u^2 - p_x^2 grows linearly with z, so a ray is a parabola z(x) and its delay is
    int (a + b z) / p_x dx (ours, closed form in the test). One knot pair, c from 1500 to 1530 m/s over 0 to 2000 m, deep
    water: every crossing within 0.05 m in depth and 2e-6 s in delay of the closed form (the 0.5 m layers' error)."""
    env = bh.OceanEnvironment(depth=6000.0, ssp_depth=[0.0, 2000.0, 6000.0], ssp_speed=[1500.0, 1530.0, 1530.0],
                              bottom_speed=1700.0, bottom_density=1.8, bottom_attenuation=0.5, ssp_interpolation="N")
    zs = 1000.0
    tr = o3.trace3d(env, 1000.0, (0.0, 0.0, zs), [1000.0, 3000.0], n_alpha=np.array([-3.0, -1.0, 1.0, 3.0]),
                    n_beta=[0.0], step=20.0)
    cr = tr["cross"]
    a, b = 1.0 / 1500.0 ** 2, (1.0 / 1530.0 ** 2 - 1.0 / 1500.0 ** 2) / 2000.0
    u0 = math.sqrt(a + b * zs)
    worst = np.zeros(2)
    for k in range(len(cr["ray"])):
        al = math.radians([-3.0, -1.0, 1.0, 3.0][cr["ray"][k]])
        px, pz0 = u0 * math.cos(al), u0 * math.sin(al)
        x = math.hypot(cr["x"][k], cr["y"][k])
        # p_z(x) = pz0 + (b / 2 / px) x;  z(x) = zs + (pz0 x + b x^2 / (4 px)) / px
        z = zs + (pz0 * x + b * x * x / (4.0 * px)) / px
        tau = (a * x + b * (zs * x + (pz0 * x * x / 2.0 + b * x ** 3 / (12.0 * px)) / px)) / px
        worst = np.maximum(worst, [abs(z - cr["z"][k]), abs(tau - cr["tau"][k])])
    assert len(cr["ray"]) == 8 and worst[0] < 0.05 and worst[1] < 2e-6, worst
