"""Bellhop's other boundary, attenuation and source options in our own tracer (opt-in, sonar-pygu): a rigid surface, an
acousto-elastic half-space above, a top reflection table; a rigid or vacuum bottom; range-dependent geoacoustics ('LL');
attenuation units; paraxial (Cerveny-type) Gaussian beams. Each against a closed form where one exists and against
Fortran Bellhop on the same input as a separate program (black box). Every bound was set after measuring and says so."""

from __future__ import annotations

import os
import pathlib
import sys
import warnings

import numpy as np
import pytest

from gpusonar.sim import bellhop as bh
from gpusonar.sim import own_rays as orr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_own_rays_tl import _image_sum, _iso, ravg  # noqa: E402

needs_bellhop = pytest.mark.skipif(bh.find_bellhop() is None and os.environ.get("GPUSONAR_REQUIRE_ORACLES", "") in ("", "0"),
                                   reason="Bellhop not available (GPUSONAR_BELLHOP)")
BASE = dict(depth=100.0, sound_speed=1500.0)
BOTTOM = dict(bottom_speed=1700.0, bottom_density=1.8, bottom_attenuation=0.5)
HALF = {"speed": 1600.0, "density": 1.5, "attenuation": 0.3}
RD, RR = np.arange(5.0, 100.0, 10.0), np.arange(200.0, 3001.0, 50.0)


def _compare(env, run_type="I", mode="incoherent", **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        o = orr.transmission_loss(env, 1000.0, 30.0, RD, RR, modes=(mode,))[mode]
    d = ravg(o) - ravg(bh.run_bellhop_tl(env, 1000.0, 30.0, RD, RR, run_type, **kw))
    return float(np.median(d)), float(np.percentile(np.abs(d), 90))


def _surface_table():
    from gpusonar.sim.propagation import rayleigh_reflection
    gd = np.linspace(0.0, 90.0, 181)
    r = np.asarray(rayleigh_reflection(np.radians(gd), 1500.0, 1600.0, 1.5, 0.3, convention="exp_plus_iwt"), complex)
    return np.column_stack([gd, np.abs(r), np.degrees(np.unwrap(np.angle(r[::-1]))[::-1])]).tolist()


def test_rigid_surface_is_the_plus_one_image():
    """A rigid surface over deep water with a matched bottom: the field is the source plus its image with coefficient
    +1, exactly (the image method, JKPS ch. 2: via secondary). Coherent TL node by node. Measured (ours, sonar-pygu):
    see the printout. Bound (set after measuring): p90 within 0.05 dB."""
    env = bh.OceanEnvironment(depth=1000.0, sound_speed=1500.0, bottom_speed=1500.0, bottom_density=1.0,
                              bottom_attenuation=0.0, surface="rigid")
    f, zs = 1000.0, 20.0
    rd, rr = np.arange(5.0, 200.0, 10.0), np.arange(200.0, 3001.0, 50.0)
    o = orr.transmission_loss(env, f, zs, rd, rr, modes=("coherent",))
    k = 2.0 * np.pi * f / 1500.0
    r1, r2 = np.hypot(rr[None, :], rd[:, None] - zs), np.hypot(rr[None, :], rd[:, None] + zs)
    exact = -20.0 * np.log10(np.abs(np.exp(-1j * k * r1) / r1 + np.exp(-1j * k * r2) / r2))
    d = np.abs(o["coherent"] - exact)
    print("rigid surface p90", np.percentile(d, 90))
    assert np.percentile(d, 90) < 0.05


@needs_bellhop
@pytest.mark.parametrize("case", ["rigid", "halfspace", "table", "rigid_bottom", "vacuum_bottom"])
def test_boundary_options_against_bellhop(case):
    """Bellhop's top options 'R', 'A' (half-space above: 1600 m/s, 1.5 g/cm^3, 0.3 dB/wavelength) and 'F' (a `.trc`
    table of the same half-space's coefficient), and bottom options 'R' and 'V' (doc/EnvironmentalFile.htm), the
    isovelocity waveguide at 1 kHz, incoherent TL range-averaged. Measured (ours, sonar-pygu): rigid / half-space / table
    tops median +0.000 / +0.001 / +0.000 dB, p90 0.070 / 0.066 / 0.067 dB (as the vacuum top's own 0.070 dB); rigid and
    vacuum bottoms -0.24 dB median, p90 0.45 dB: ours louder, and traced against the exact image sum
    (`test_rigid_and_vacuum_bottoms_against_the_image_sum`): with every angle trapped both codes lose the paths beyond
    the fan; at a +-89 deg fan ours is within 0.03 dB (coherent) of the exact field, Bellhop 0.48 to 0.85 dB too quiet:
    Bellhop is the one off. Bounds (set after measuring): tops median 0.1, p90 0.3 dB; bottoms median 0.4,
    p90 0.8 dB. Writing Bellhop's half-space top, a '/' in the profile lines took the half-space's density and attenuation
    into the water (seen in its printout): the profile lines are written out in full there (bellhop.write_env)."""
    kw = dict(BASE)
    if case == "rigid":
        env = bh.OceanEnvironment(surface="rigid", **kw, **BOTTOM)
    elif case == "halfspace":
        env = bh.OceanEnvironment(surface="halfspace", surface_halfspace=HALF, **kw, **BOTTOM)
    elif case == "table":
        env = bh.OceanEnvironment(surface="table", surface_table=_surface_table(), **kw, **BOTTOM)
    else:
        env = bh.OceanEnvironment(bottom_boundary=case.split("_")[0], **kw)
    med, p90 = _compare(env)
    print(case, med, p90)
    if case.endswith("bottom"):
        assert abs(med) < 0.4 and p90 < 0.8
    else:
        assert abs(med) < 0.1 and p90 < 0.3


GEO = [{"speed": 1700.0, "density": 1.8, "attenuation": 0.5}, {"speed": 1550.0, "density": 1.5, "attenuation": 1.0},
       {"speed": 1800.0, "density": 2.0, "attenuation": 0.2}]


@needs_bellhop
def test_range_dependent_geoacoustics_take_the_left_point_as_bellhop_does():
    """Bellhop's long-format `.bty` ('LL', doc/ATI_BTY_File.htm) with three half-spaces at 0, 1.5 and 3 km over a level
    100 m bed. The documentation does not say what holds between two points; against Bellhop as a black box (ours,
    sonar-pygu): the left point's half-space on each segment, median +0.001 dB, p90 0.047 dB; the coefficient linear in
    range +1.33 / 2.79 dB. So `geoacoustics_rule` defaults to `left`. Bounds (set after measuring): left median 0.1, p90
    0.3 dB; linear at least 0.5 dB farther in the median."""
    bat = [[0.0, 100.0], [1500.0, 100.0], [3000.0, 100.0]]
    left = _compare(bh.OceanEnvironment(bathymetry=bat, geoacoustics_by_range=GEO, **BASE, **BOTTOM))
    lin = _compare(bh.OceanEnvironment(bathymetry=bat, geoacoustics_by_range=GEO, geoacoustics_rule="linear", **BASE, **BOTTOM))
    print("left", left, "linear", lin)
    assert abs(left[0]) < 0.1 and left[1] < 0.3 and abs(lin[0]) > abs(left[0]) + 0.5


@needs_bellhop
@pytest.mark.parametrize("unit", ["F", "Q", "N", "M"])
def test_attenuation_units_against_bellhop_given_its_own_letter(unit):
    """The bottom's 0.5 dB/wavelength typed in another of Bellhop's units (TOPOPT(3:3)) and converted by
    `bellhop.attenuation_db_per_wavelength`; Bellhop is given the raw value with its own letter (the written file edited)
    as a black box. Measured (ours, sonar-pygu): F, Q, N, M +0.000 dB median, p90 0.070 dB (as with 'W' itself).
    Bounds (set after measuring): median 0.05 dB, p90 0.2 dB."""
    raw = {"F": 0.5 * 1000.0 / 1700.0, "Q": 54.58 / 2.0 / 0.5, "N": 0.5 / (20.0 * np.log10(np.e) * 1.7),
           "M": 0.5 / 1.7}[unit]
    env = bh.OceanEnvironment(bottom_speed=1700.0, bottom_density=1.8, bottom_attenuation=raw, attenuation_units=unit,
                              attenuation_frequency=1000.0, **BASE)

    def edit(lines):
        lines[3] = lines[3].replace("CVW", "CV" + unit)
        i = [k for k, line in enumerate(lines) if line.startswith("'A'")][0] + 1
        parts = lines[i].split()
        parts[4] = f"{raw:.6f}"
        lines[i] = " ".join(parts)
        return lines
    med, p90 = _compare(env, env_edit=edit)
    print(unit, env.bottom_attenuation, med, p90)
    assert abs(med) < 0.05 and p90 < 0.2


def test_cerveny_beams_against_the_image_sum_and_the_lloyd_mirror():
    """Paraxial Gaussian beams (Porter and Bucker 1987; `construction: cerveny`, space-filling eps): the isovelocity
    waveguide (601 rays) against the image sum range-averaged, and deep water over a matched bottom (source 300 m,
    receivers 205 to 395 m) against the exact two-path field node by node. Measured (ours, sonar-pygu): waveguide median
    -0.03 dB, max 0.30 dB (2001 rays: -0.07 / 0.55 dB); Lloyd mirror node p90 0.013 dB. Bounds (set after measuring):
    waveguide max 0.6 dB, Lloyd p90 0.05 dB."""
    f, zs = 1000.0, 30.0
    exc, _ = _image_sum(RD, RR, zs, f)
    o = orr.transmission_loss(_iso(), f, zs, RD, RR, modes=("coherent",), construction="cerveny", n_rays=601)
    d = ravg(o["coherent"]) - ravg(exc)
    env = bh.OceanEnvironment(depth=1000.0, sound_speed=1500.0, bottom_speed=1500.0, bottom_density=1.0,
                              bottom_attenuation=0.0)
    rd2 = np.arange(205.0, 400.0, 10.0)
    o2 = orr.transmission_loss(env, f, 300.0, rd2, RR, modes=("coherent",), construction="cerveny", n_rays=1001)
    k = 2.0 * np.pi * f / 1500.0
    r1, r2 = np.hypot(RR[None, :], rd2[:, None] - 300.0), np.hypot(RR[None, :], rd2[:, None] + 300.0)
    ll = -20.0 * np.log10(np.abs(np.exp(-1j * k * r1) / r1 - np.exp(-1j * k * r2) / r2))
    p90 = np.percentile(np.abs(o2["coherent"] - ll), 90)
    print("waveguide median", np.median(d), "max", np.abs(d).max(), "Lloyd p90", p90)
    assert np.abs(d).max() < 0.6 and p90 < 0.05


@needs_bellhop
def test_cerveny_beams_against_bellhops_paraxial_beams():
    """Bellhop's paraxial beams as a black box: RunType beam letter 'R' (ray-centred) with the beam-type line "'MS' 1.0
    100.0" and "1 4 'P'" after the box line, as in the BELLHOP manual's Dickins example (Sec. 6.2; the meaning of 'MS',
    epmult and Rloop is not documented there). Measured (ours, sonar-pygu): Bellhop 'CR' is +0.56 dB median (p90 1.30)
    off the exact image sum, ours -0.03 dB; so ours is compared with the exact sum (previous test) and with Bellhop
    within the sum of the two departures. Bound (set after measuring): range-averaged median within 1.0 dB of Bellhop."""
    f, zs = 1000.0, 30.0

    def edit(lines):
        return lines[:-1] + [lines[-1], "'MS' 1.0 100.0", "1 4 'P'"] if lines[-1] else lines[:-2] + [lines[-2], "'MS' 1.0 100.0", "1 4 'P'", ""]
    o = orr.transmission_loss(_iso(), f, zs, RD, RR, modes=("coherent",), construction="cerveny", n_rays=601)
    b = bh.run_bellhop_tl(_iso(), f, zs, RD, RR, "CR", env_edit=edit)
    d = ravg(o["coherent"]) - ravg(b)
    print("cerveny - Bellhop CR median", np.median(d), "p90", np.percentile(np.abs(d), 90))
    assert abs(np.median(d)) < 1.0


@needs_bellhop
def test_loss_parameter_unit_and_line_source_against_bellhop():
    """Two normalisations the documentation leaves open, fixed against Bellhop as a black box (ours, sonar-pygu):
    'L' (loss parameter) acts as delta itself: with dB/wavelength = 40 pi log10(e) L ours is 0.00002 dB off Bellhop,
    with half of it (a loss tangent) 0.72 dB; a line source ('X') is Bellhop's with |A|^2 = 16 pi c / (c_s |q|): the 2-D
    Green's function's 1 / (8 pi k) was 10 log10(128 pi^2 k) dB lower, to 0.002 dB at 0.5, 1 and 2 kHz. Bounds (set after
    measuring): L median 0.05 dB; the line source median 0.1 dB and p90 0.5 dB, coherent and incoherent."""
    raw = 0.5 / 54.58
    env = bh.OceanEnvironment(bottom_speed=1700.0, bottom_density=1.8, bottom_attenuation=raw, attenuation_units="L", **BASE)

    def edit(lines):
        lines[3] = lines[3].replace("CVW", "CVL")
        i = [k for k, line in enumerate(lines) if line.startswith("'A'")][0] + 1
        parts = lines[i].split()
        parts[4] = f"{raw:.6f}"
        lines[i] = " ".join(parts)
        return lines
    med, _ = _compare(env, env_edit=edit)
    assert abs(med) < 0.05, med
    env = bh.OceanEnvironment(**BASE, **BOTTOM)
    for mode, rt in (("incoherent", "IGOX"), ("coherent", "CGOX")):
        o = orr.transmission_loss(env, 1000.0, 30.0, RD, RR, modes=(mode,), source_type="line")[mode]
        d = ravg(o) - ravg(bh.run_bellhop_tl(env, 1000.0, 30.0, RD, RR, rt))
        print("line", mode, np.median(d), np.percentile(np.abs(d), 90))
        assert abs(np.median(d)) < 0.1 and np.percentile(np.abs(d), 90) < 0.5


def _have_cpp_options():
    from gpusonar.sim import engine as _engine
    return _engine.HAVE_CPP and hasattr(_engine.core, "sim_own_rays_gauss_beams")


@pytest.mark.skipif(not _have_cpp_options(), reason="the extension module has no sim_own_rays_gauss_beams (older than the sources)")
@pytest.mark.parametrize("case", ["spline", "rigid_top", "halfspace_top", "geoacoustics", "plane_wave"])
def test_the_cpp_engine_equals_numpy_on_the_new_options(case):
    """libs/sim own_rays.cpp against sim/own_rays.py `trace` with each new trace-level option (sonar-pygu): a spline
    profile (the fine c-linear layers the medium hands both), a surface table, range-dependent geoacoustics, the
    plane-wave p-q solution and its branch count. Ray by ray at every receiver range, 1e-9 relative, as the default
    path's parity test (`test_own_rays.py::test_the_cpp_engine_equals_numpy`)."""
    kw = dict(BASE, **BOTTOM)
    plane = False
    if case == "spline":
        env = bh.OceanEnvironment(depth=100.0, ssp_depth=[0.0, 30.0, 60.0, 100.0], ssp_speed=[1510.0, 1505.0, 1495.0, 1492.0],
                                  ssp_interpolation="S", **BOTTOM)
    elif case == "rigid_top":
        env = bh.OceanEnvironment(surface="rigid", **kw)
    elif case == "halfspace_top":
        env = bh.OceanEnvironment(surface="halfspace", surface_halfspace=HALF, **kw)
    elif case == "geoacoustics":
        env = bh.OceanEnvironment(bathymetry=[[0.0, 100.0], [1500.0, 90.0], [3000.0, 100.0]], geoacoustics_by_range=GEO, **kw)
    else:
        env = bh.OceanEnvironment(depth=100.0, ssp_depth=[0.0, 30.0, 100.0], ssp_speed=[1510.0, 1505.0, 1490.0], **BOTTOM)
        plane = True
    rr = np.arange(250.0, 2001.0, 250.0)          # a +-30 deg fan to 2 km: the NumPy trace through fine layers is slow
    a = orr.trace(env, 1000.0, 30.0, rr, angles=(-30.0, 30.0), n_rays=201, plane_wave=plane)
    b = orr.trace_cpp(env, 1000.0, 30.0, rr, angles=(-30.0, 30.0), n_rays=201, plane_wave=plane)
    assert np.allclose(a["alpha"], b["alpha"], rtol=0.0, atol=1e-15)
    ca, cb = a["cross"], b["cross"]
    assert np.array_equal(ca["have"], cb["have"])
    for key in ("n_surface", "n_bottom", "n_caustic") + (("n_branch",) if plane else ()):
        assert np.array_equal(ca[key], cb[key]), key
    h = ca["have"]
    for key in ("z", "tau", "xi", "zeta", "c", "q", "p") + (("q1", "p1") if plane else ()):
        scale = np.max(np.abs(ca[key][h])) + 1e-300
        assert np.max(np.abs(ca[key][h] - cb[key][h])) <= 1e-9 * scale, key
    assert np.allclose(ca["refl"][h], cb["refl"][h], rtol=1e-9, atol=1e-12)


@pytest.mark.skipif(not _have_cpp_options(), reason="the extension module has no sim_own_rays_gauss_beams (older than the sources)")
def test_cpp_gaussian_beams_equal_numpy():
    """`_gauss_arrivals` on the C++ engine (`gauss_beams`, OpenMP over ranges) against the NumPy blocks on one trace: the
    same arrivals node by node, delays to 1e-10 s and amplitudes to 1e-9 relative, with a source pattern and without."""
    env = bh.OceanEnvironment(depth=100.0, ssp_depth=[0.0, 30.0, 100.0], ssp_speed=[1510.0, 1505.0, 1490.0], **BOTTOM)
    rd, rr = np.arange(5.0, 100.0, 10.0), np.arange(250.0, 3001.0, 250.0)
    tr = orr.trace(env, 1000.0, 30.0, rr, n_rays=401)
    for pattern in (None, [[-90.0, -20.0], [0.0, 0.0], [90.0, -20.0]]):
        a = orr.arrivals(env, 1000.0, 30.0, rd, rr, traced=tr, construction="gaussian", source_pattern=pattern)
        b = orr.arrivals(env, 1000.0, 30.0, rd, rr, traced=dict(tr, engine="cpp"), construction="gaussian", source_pattern=pattern)
        for iz in range(len(rd)):
            for ir in range(len(rr)):
                assert len(a.delay[iz][ir]) == len(b.delay[iz][ir])
                assert np.allclose(a.delay[iz][ir], b.delay[iz][ir], rtol=0.0, atol=1e-10)
                assert np.allclose(a.amplitude[iz][ir], b.amplitude[iz][ir], rtol=1e-9, atol=1e-15)
                assert np.array_equal(a.n_surface[iz][ir], b.n_surface[iz][ir])


@pytest.mark.skipif(not _have_cpp_options(), reason="the extension module has no sim_own_rays_gauss_beams (older than the sources)")
def test_cpp_hat_assembly_equals_numpy(monkeypatch):
    """The default hat construction's sums in C++ (the default on the C++ engine since the owner's decision of
    2026-12-09; GPUSONAR_OWN_HAT_NUMPY=1 selects NumPy) against NumPy, the reference, on one trace, with image beams
    near the surface and the bed: the same arrivals node by node, delays to 1e-10 s and amplitudes to 1e-9 relative
    (measured 5.6e-12: not bit for bit)."""
    env = bh.OceanEnvironment(depth=100.0, ssp_depth=[0.0, 30.0, 100.0], ssp_speed=[1510.0, 1505.0, 1490.0], **BOTTOM)
    rd, rr = np.arange(1.0, 100.0, 7.0), np.arange(250.0, 3001.0, 250.0)
    tr = dict(orr.trace(env, 1000.0, 30.0, rr, n_rays=401), engine="cpp")
    monkeypatch.setenv("GPUSONAR_OWN_HAT_NUMPY", "1")
    a = orr.arrivals(env, 1000.0, 30.0, rd, rr, traced=tr)
    monkeypatch.delenv("GPUSONAR_OWN_HAT_NUMPY")
    b = orr.arrivals(env, 1000.0, 30.0, rd, rr, traced=tr)
    worst = 0.0
    for iz in range(len(rd)):
        for ir in range(len(rr)):
            assert len(a.delay[iz][ir]) == len(b.delay[iz][ir])
            assert np.allclose(a.delay[iz][ir], b.delay[iz][ir], rtol=0.0, atol=1e-10)
            assert np.allclose(a.amplitude[iz][ir], b.amplitude[iz][ir], rtol=1e-9, atol=1e-15)
            if len(a.amplitude[iz][ir]):
                worst = max(worst, float(np.max(np.abs(a.amplitude[iz][ir] - b.amplitude[iz][ir]) / np.abs(a.amplitude[iz][ir]))))
    print("worst relative amplitude difference", worst)


def test_a_ray_standing_just_outside_its_layer_no_longer_stalls():
    """The stall found on a spline's knot (sonar-pygu), constructed on a plain c-linear profile: a ray 1e-8 m below its
    layer's lower edge, moving up along it (zeta -1e-12 s/m). The landing step cannot bracket it (h comes back 0: before
    the fix the ray repeated that zero step to the 400000-iteration cap); `_unstall` puts it on the edge, and the next
    step moves it. Only a zero step acts, so no ray that moved before moves differently."""
    env = bh.OceanEnvironment(depth=100.0, ssp_depth=[0.0, 30.0, 100.0], ssp_speed=[1510.0, 1505.0, 1490.0], **BOTTOM)
    med = orr.Medium(env, 5000.0)
    j = np.array([0])                                          # the layer 0 to 30 m
    k = med.range_cell(np.array([1000.0]))
    c = float(med.c_at(1000.0, 30.0))
    s0 = {"r": np.array([1000.0]), "z": np.array([30.0 + 1e-8]), "xi": np.array([np.sqrt(1.0 / c ** 2 - 1e-24)]),
          "zeta": np.array([-1e-12]), "tau": np.zeros(1), "q": np.ones(1), "p": np.zeros(1)}
    h = orr._step_limit(med, s0, k, j, 50.0)
    s1, h = orr._land(med, s0, k, j, h, 1e-9)
    assert h[0] == 0.0                                         # the old code's stall
    orr._unstall(med, s1, h, j)
    assert s1["z"][0] == 30.0
    h2 = orr._step_limit(med, s1, k, j, 50.0)
    s2, h2 = orr._land(med, s1, k, j, h2, 1e-9)
    assert h2[0] > 0.0 and s2["r"][0] > 1000.0


@pytest.mark.parametrize("kind,coef", [("rigid", 1.0), ("vacuum", -1.0)])
def test_rigid_and_vacuum_bottoms_against_the_image_sum(kind, coef):
    """A rigid (+1) or pressure-release (-1) bottom under a pressure-release surface, 100 m isovelocity, 1 kHz, source
    30 m: the exact field is the image sum (every image, coefficient (-1)^ns coef^nb; JKPS ch. 2: via secondary). Every
    angle is trapped, so the fan must reach near 90 deg. Measured (ours, sonar-pygu), range-averaged coherent / incoherent
    median off the exact sum: +-80 deg fan 0.82 / 0.45 dB (rigid), 0.29 / 0.45 dB (vacuum); +-89 deg 0.012 / 0.145 and
    0.025 / 0.145 dB. Bellhop at +-89 deg: coherent 0.85 / 0.48 dB, incoherent 0.63 dB. Bounds (set after measuring), +-89
    deg: coherent median 0.1 dB, incoherent 0.3 dB."""
    from test_own_rays import _counts
    f, zs = 1000.0, 30.0
    k = 2.0 * np.pi * f / 1500.0
    p = np.zeros((len(RD), len(RR)), complex)
    inten = np.zeros((len(RD), len(RR)))
    for m in range(-400, 401):
        for zi in (2 * m * 100.0 + zs, 2 * m * 100.0 - zs):
            for iz, z in enumerate(RD):
                ns, nb = _counts(zi, z, 100.0)
                big_r = np.hypot(RR, z - zi)
                p[iz] += (-1.0) ** ns * coef ** nb / big_r * np.exp(-1j * k * big_r)
                inten[iz] += 1.0 / big_r ** 2
    env = bh.OceanEnvironment(depth=100.0, sound_speed=1500.0, bottom_boundary=kind)
    o = orr.transmission_loss(env, f, zs, RD, RR, modes=("coherent", "incoherent"), angles=(-89.0, 89.0))
    dc = np.median(ravg(o["coherent"]) - ravg(-20.0 * np.log10(np.abs(p))))
    di = np.median(ravg(o["incoherent"]) - ravg(-10.0 * np.log10(inten)))
    print(kind, dc, di)
    assert abs(dc) < 0.1 and abs(di) < 0.3
