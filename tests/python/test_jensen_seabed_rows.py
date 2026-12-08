"""The seabed rows of Jensen, Kuperman, Porter and Schmidt (2011), Table 1.3 (configs/sediments.yaml jensen_2011_*,
sonar-z25q): stored values against the table, the reflection coefficient the simulator applies against a closed form
written here independently and against BOUNCE (Acoustics Toolbox, GPL-3, run as a separate process, opt-in), which
tiers carry the shear, and a bottom-bounce echo in a simulated record against the sonar equation with that
coefficient, both engines; the same end-to-end check on two existing rows (medium_sand, rock).

Table typed again here from the owner's photograph of Table 1.3 (not from the YAML): name -> (rho_b / rho_w, c_p m/s,
alpha_p dB/lambda, c_s m/s or None, alpha_s dB/lambda); c_w = 1500 m/s and rho_w = 1000 kg/m3 as the table states."""

import math
import warnings

import numpy as np
import pytest

from gpusonar import envbuild as eb
from gpusonar.sim import bottom, propagation

TABLE_1_3 = {
    "clay": (1.5, 1500.0, 0.2, None, 1.0), "silt": (1.7, 1575.0, 1.0, None, 1.5), "sand": (1.9, 1650.0, 0.8, None, 2.5),
    "gravel": (2.0, 1800.0, 0.6, None, 1.5), "moraine": (2.1, 1950.0, 0.4, 600.0, 1.0), "chalk": (2.2, 2400.0, 0.2, 1000.0, 0.5),
    "limestone": (2.4, 3000.0, 0.1, 1500.0, 0.2), "basalt": (2.7, 5250.0, 0.1, 2500.0, 0.2),
}
CP_OVER_CW = {"clay": 1.00, "silt": 1.05, "sand": 1.1, "gravel": 1.2, "moraine": 1.3, "chalk": 1.6, "limestone": 2.0, "basalt": 3.5}
ROWS = {f"jensen_2011_{k}": v for k, v in TABLE_1_3.items()}
ELASTIC = [n for n, v in ROWS.items() if v[3] is not None]
DB_PER_LAMBDA = 40.0 * math.pi / math.log(10.0)     # dB per wavelength per unit loss parameter (J&R (9.23); ours)


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


# --- the stored values ----------------------------------------------------------------------------------------------

def test_each_row_is_table_1_3():
    for name, (rho, cp, ap, cs, as_) in ROWS.items():
        assert CP_OVER_CW[name.split("_")[-1]] == pytest.approx(cp / 1500.0, abs=5e-3)          # the table's own two columns
        par = bottom.sediment_reflection(name)
        assert par["rho"] == pytest.approx(rho, rel=1e-12) and par["nu"] == pytest.approx(cp / 1500.0, rel=1e-12)
        assert par["delta"] * DB_PER_LAMBDA == pytest.approx(ap, abs=5e-6)
        half = bottom.halfspace(name, 1500.0)
        assert half["speed"] == pytest.approx(cp) and half["attenuation"] == pytest.approx(ap, abs=5e-6)
        if cs is None:                                    # clay "< 100", silt/sand/gravel depth-dependent: fluid rows
            assert "nu_t" not in par and "shear_speed" not in half and "fluid" in bottom.sediment_table()[name]["note"].lower()
        else:
            assert half["shear_speed"] == pytest.approx(cs) and half["shear_attenuation"] == pytest.approx(as_, abs=5e-6)
        assert bottom.is_reflection_only(name)
        assert "Table 1.3" in bottom.sediment_table()[name]["source"] and bottom.sediment_table()[name]["status"] == "confirmed"


def test_catalogue_names_and_the_rows_left_alone():
    """moraine, chalk, limestone now resolve (they were refused before sonar-z25q); clay, silt, sand, gravel and basalt keep
    the tree's own rows. Those rows DISAGREE with Table 1.3 (recorded here, not edited): density ratio, speed ratio."""
    assert [eb.seabed(n) for n in ("moraine", "chalk", "limestone")] == ["jensen_2011_moraine", "jensen_2011_chalk", "jensen_2011_limestone"]
    assert eb.seabed_parameters("chalk")["shear_speed"] == pytest.approx(1000.0)
    tree = {"clay": "clay", "silt": "medium_silt", "sand": "medium_sand", "gravel": "sandy_gravel", "basalt": "crust1_oceanic_basalt"}
    assert {k: eb.SEABED_CATALOGUE[k] for k in tree} == tree
    for k, row in tree.items():
        mine, theirs = bottom.sediment_reflection(row), TABLE_1_3[k]
        assert abs(mine["rho"] - theirs[0]) > 0.05 and abs(mine["nu"] - theirs[1] / 1500.0) > 0.01, (k, mine, theirs)


# --- the coefficient the simulator applies, against a closed form written here -------------------------------------------

def closed_form(grazing, rho, cp, ap, cs=None, as_=0.0, cw=1500.0):
    """Fluid over a fluid or elastic half-space, from impedances (Brekhovskikh's form, ours as written): complex speeds
    c / (1 + i delta), delta = alpha / (40 pi / ln 10) (J&R's convention, exp(-i w t)), vertical wavenumbers on the branch
    that decays into the bed, Z = rho w / k_z, Z_eff = Z_p cos^2(2 g_s) + Z_s sin^2(2 g_s), g_s the shear angle from the
    normal (sin g_s = c_s cos(grazing) / c_w); R = (Z_eff - Z_w) / (Z_eff + Z_w). Density re water."""
    g = np.asarray(grazing, dtype=float)
    cosg = np.cos(g)

    def kz(c):
        k = np.sqrt((1.0 / c) ** 2 - (cosg / cw) ** 2 + 0j)
        return np.where(k.imag < 0, -k, k)

    zw = 1.0 / kz(cw)
    cpc = cp / (1.0 + 1j * ap / DB_PER_LAMBDA)
    zp = rho / kz(cpc)
    if cs is None:
        return (zp - zw) / (zp + zw)
    csc = cs / (1.0 + 1j * as_ / DB_PER_LAMBDA)
    zs = rho / kz(csc)
    sin2 = (csc * cosg / cw) ** 2
    cos2gs = 1.0 - 2.0 * sin2
    zeff = zp * cos2gs**2 + zs * (1.0 - cos2gs**2)
    return (zeff - zw) / (zeff + zw)


@pytest.mark.parametrize("name", list(ROWS))
def test_simulators_coefficient_is_the_closed_form(name):
    """bottom.reflection (all tiers' coefficient), propagation.rayleigh_reflection (image-source NumPy) and the C++
    core.sim_rayleigh_reflection, at 0.05-90 deg, against the closed form above from the table's alpha: within 5e-6 (the
    stored loss parameters are rounded to 7 decimals: measured worst 1.6e-6); with the stored delta: within 1e-10."""
    from gpusonar import _gpusonar as core
    rho, cp, ap, cs, as_ = ROWS[name]
    g = np.radians(np.linspace(0.05, 90.0, 721))
    want = closed_form(g, rho, cp, ap, cs, as_)
    got = bottom.reflection(g, **bottom.sediment_reflection(name))
    half = bottom.halfspace(name, 1500.0)
    assert np.max(np.abs(got - want)) < 5e-6
    par = bottom.sediment_reflection(name)
    want = closed_form(g, rho, cp, par["delta"] * DB_PER_LAMBDA, cs, par.get("delta_t", 0.0) * DB_PER_LAMBDA)
    assert np.max(np.abs(got - want)) < 1e-10
    assert np.max(np.abs(np.abs(propagation.rayleigh_reflection(g, 1500.0, **half)) - np.abs(want))) < 1e-10
    assert np.max(np.abs(np.abs(core.sim_rayleigh_reflection(g, 1500.0, **half)) - np.abs(want))) < 1e-10


def test_existing_rows_too():
    for name in ("medium_sand", "rock", "clay"):
        p = bottom.sediment_reflection(name)
        g = np.radians(np.linspace(0.05, 90.0, 361))
        cs = p["nu_t"] * 1500.0 if "nu_t" in p else None
        want = closed_form(g, p["rho"], p["nu"] * 1500.0, p["delta"] * DB_PER_LAMBDA, cs, p.get("delta_t", 0.0) * DB_PER_LAMBDA)
        assert np.max(np.abs(bottom.reflection(g, **p) - want)) < 1e-10, name


@pytest.mark.parametrize("name", list(ROWS))
def test_critical_angles_where_the_physics_puts_them(name):
    """Lossless (alpha = 0) versions of each row: compressional critical grazing angle acos(c_w / c_p). A fluid row and a row
    whose shear is faster than the water (basalt: shear critical acos(1500 / 2500) = 53.13 deg) reflect totally below the
    smallest critical angle; with shear slower than or equal to the water (moraine, chalk, limestone) the shear wave
    carries energy away at every angle, so |R| < 1 below the compressional critical angle too. Above it |R| falls."""
    rho, cp, _, cs, _ = ROWS[name]
    if cp <= 1500.0:                      # clay: c_p = c_w, no critical angle; |R| < 1 at every angle
        g = np.radians(np.linspace(0.5, 90.0, 90))
        assert np.all(np.abs(bottom.reflection(g, **bottom.sediment_reflection(name))) < 1.0)
        return
    tc = math.acos(1500.0 / cp)
    lossless = dict(rho=rho, nu=cp / 1500.0, delta=0.0, **({} if cs is None else {"nu_t": cs / 1500.0, "delta_t": 0.0}))
    below = np.radians(np.linspace(0.5, math.degrees(tc) - 0.5, 50))
    r_below = np.abs(bottom.reflection(below, **lossless))
    if cs is None or cs > 1500.0:
        limit = tc if cs is None else min(tc, math.acos(1500.0 / cs))
        inside = below < limit - 1e-9
        np.testing.assert_allclose(r_below[inside], 1.0, atol=1e-9)
    else:
        assert np.all(r_below < 1.0 - 1e-6)
    just_above = np.abs(bottom.reflection(np.array([tc + math.radians(2.0)]), **lossless))[0]
    at = np.abs(bottom.reflection(np.array([tc - math.radians(1e-6)]), **lossless))[0]
    assert just_above < at - 0.02, (name, at, just_above)
    # a fluid row with attenuation reflects less than total below critical (an elastic row's attenuation can raise |R|
    # where the lossless shear takes energy, so it is held to the closed form instead, above)
    if cs is None:
        lossy = np.abs(bottom.reflection(below, **bottom.sediment_reflection(name)))
        assert np.all(lossy < 1.0) and np.all(lossy <= r_below + 1e-12)


@pytest.mark.parametrize("name", list(ROWS) + ["medium_sand", "rock"])
def test_against_bounce(name):
    """BOUNCE (Acoustics Toolbox, separate process; GPUSONAR_KRAKEN_DIR, oracle gate) at 1 kHz, 1-89 deg: our coefficient
    (exp(-i w t), conjugated for AT's exp(+i w t); the 0.01 m water layer BOUNCE needs on top removed by its phase
    2 k h sin g) agrees within 1e-4 complex when BOUNCE is given the same complex speeds (AT's c (1 - i a) with
    c = c0 / (1 + delta^2), a = delta, equals our c0 / (1 + i delta) exactly). Given the row's speeds as they are, the two
    attenuation conventions differ by O(delta^2): measured max ||R| difference| 1.7e-3 (sand rows), 2.8e-2 (rock, shear
    delta 0.085), 3.2e-3 (jensen_2011_silt, 1.0 dB/lambda), < 5e-4 for the elastic Table 1.3 rows: asserted below as
    < 4e-3 and, for rock, < 3e-2."""
    from test_wave_oracles import _require_bounce, _run_bounce
    _require_bounce()                      # skips "BOUNCE not installed (set GPUSONAR_KRAKEN_DIR)": the oracle gate
    f, h = 1000.0, 0.01
    k = 2.0 * math.pi * f / 1500.0
    half = quiet(bottom.halfspace, name, 1500.0)
    same = dict(half, speed=half["speed"] / (1.0 + (half["attenuation"] / DB_PER_LAMBDA) ** 2))
    if "shear_speed" in half:
        same["shear_speed"] = half["shear_speed"] / (1.0 + (half["shear_attenuation"] / DB_PER_LAMBDA) ** 2)
    water = {"thickness_m": h, "speed": 1500.0, "density": 1.0, "attenuation": 0.0}
    deg, rb = _run_bounce(f, 1500.0, [water], same, npts=50)
    m = (deg >= 1.0) & (deg <= 89.0)
    g = np.radians(deg[m])
    ours = quiet(bottom.reflection, g, **quiet(bottom.sediment_reflection, name))
    assert np.max(np.abs(np.conj(ours) * np.exp(-2j * k * h * np.sin(g)) - rb[m])) < 1e-4
    deg2, rb2 = _run_bounce(f, 1500.0, [water], half, npts=50)
    m2 = (deg2 >= 1.0) & (deg2 <= 89.0)
    diff = np.max(np.abs(np.abs(quiet(bottom.reflection, np.radians(deg2[m2]), **quiet(bottom.sediment_reflection, name))) - np.abs(rb2[m2])))
    assert diff < (3e-2 if name == "rock" else 4e-3), diff


# --- which tiers carry the shear --------------------------------------------------------------------------------------

def test_tiers_carry_the_shear_or_say_they_do_not():
    """image_source, refracted and the eigenray tier's OceanEnvironment (own_rays and Bellhop) take a Table 1.3 elastic row
    as elastic; the `sediment` (penetration) tier warns that it ignores shear unless elastic_shear; the scattering models
    refuse a reflection-only row (no silent pass)."""
    from gpusonar.sim import ImageSourceProvider
    from gpusonar.sim.bellhop import OceanEnvironment
    from gpusonar.sim.refraction import RefractedProvider
    src, pt = np.array([0.0, 0.0, 30.0]), np.array([[60.0, 0.0, 40.0]])
    g = math.atan2(50.0, 60.0)
    r = bottom.reflection(np.array([g]), **bottom.sediment_reflection("jensen_2011_chalk"))[0]
    for engine in ("numpy", "cpp"):
        el = quiet(ImageSourceProvider, 1500.0, surface_z=None, bottom_z=60.0, max_order=1, bottom={"sediment": "jensen_2011_chalk"}, engine=engine)
        fl = quiet(ImageSourceProvider, 1500.0, surface_z=None, bottom_z=60.0, max_order=1, bottom={"sediment": "jensen_2011_chalk", "shear_speed": 0.0}, engine=engine)
        a_el = _bottom_path_amplitude(el.eigenrays(src, pt), 60.0)
        a_fl = _bottom_path_amplitude(fl.eigenrays(src, pt), 60.0)
        rb = math.hypot(60.0, 50.0)
        assert a_el * rb == pytest.approx(abs(r), rel=1e-6), engine      # the elastic coefficient, spherical spreading
        assert abs(a_el - a_fl) / a_fl > 0.01                              # and the shear makes a difference here
    env = quiet(OceanEnvironment, depth=60.0, sound_speed=1500.0, sediment="jensen_2011_chalk")
    assert env.bottom_shear_speed == pytest.approx(1000.0) and env.bottom_shear_attenuation == pytest.approx(0.5, abs=5e-6)
    for engine in ("numpy", "cpp"):
        rp = quiet(RefractedProvider, 1500.0, {"depth": [0.0, 60.0], "speed": [1500.0, 1500.0]}, surface_z=None, bottom_z=60.0,
                   bottom=bottom.halfspace("jensen_2011_chalk", 1500.0), max_order=1, engine=engine)
        assert _bottom_path_amplitude(rp.eigenrays(src, pt), 60.0) * math.hypot(60.0, 50.0) == pytest.approx(abs(r), rel=1e-3), engine
    with pytest.warns(UserWarning, match="shear"):
        propagation.make_provider("sediment", 1500.0, {"bottom": {"sediment": "jensen_2011_chalk"}, "interface_z": 60.0, "frequency": 5000.0, "penetration": "fluid"})
    with pytest.raises((ValueError, KeyError)):
        bottom.sediment("jensen_2011_chalk")


def _bottom_path_amplitude(eig, bottom_z):
    """|amplitude| of the one-bottom-bounce path (n_bottom 1, no surface) of the first field point."""
    sel = np.asarray(eig.valid)[0] & (np.asarray(eig.n_bottom)[0] == 1) & (np.asarray(eig.n_surface)[0] == 0)
    assert np.count_nonzero(sel) == 1
    return float(np.abs(np.asarray(eig.amplitude)[0][sel][0]))


# --- end to end: a simulated record against the sonar equation ------------------------------------------------------------

SL_DB, SENS_DB = 200.0, -190.0


def _one_element_sonar():
    from gpusonar.sonar import SonarModel
    return SonarModel.from_config({
        "name": "one_omni", "mode": "flank", "nominal_sound_speed": 1500.0,
        "array": {"layout": "uniform_line", "count": 1, "pitch": 0.05, "axis": [1.0, 0.0, 0.0], "boresight": [0.0, 1.0, 0.0]},
        "transmit": {"kind": "point", "lever_arm": [0.0, 0.0, 0.0],
                     "waveform": {"type": "lfm", "f_start": 10.0e+3, "f_stop": 20.0e+3, "duration": 2.0e-3, "window_alpha": 0.1,
                                  "source_level_db_rms": SL_DB}},
        "receive": {"kind": "baseband", "sample_rate": 24.0e+3, "window": {"range": [40.0, 110.0]}, "sensitivity_db": SENS_DB,
                    "gain_db": 0.0, "adc_bits": 24, "adc_full_scale": 5.0}})


def _peaks(name, engine):
    """Matched-filter peaks (16x band-limited interpolation) of the three two-way arrivals of a point (TS 0 dB) 60 m off a
    single omnidirectional element at 30 m over a bed at 60 m, target at 40 m: direct-direct, the two direct-bottom
    paths (equal length, summed), bottom-bottom (grazing atan(50 / 60) = 39.81 deg)."""
    from gpusonar import _gpusonar as core
    from gpusonar.sim import ImageSourceProvider, build_scene, make_pose, simulate_ping
    sonar = _one_element_sonar()
    scene = build_scene([{"type": "points", "positions": [[0.0, 60.0, 40.0]], "target_strength_db": 0.0}])
    kw = {"bottom_coefficient": 1.0} if name == "rigid" else {"bottom": {"sediment": name}}
    prov = quiet(ImageSourceProvider, 1500.0, surface_z=None, bottom_z=60.0, max_order=1, engine=engine, **kw)
    rec = quiet(simulate_ping, sonar, make_pose(position=(0.0, 0.0, 30.0)), scene, environment={"sound_speed": 1500.0},
                provider=prov, adc=False, engine=engine, absorption_model="none")
    core.pulse_compress(rec, window="none")
    x = np.asarray(rec.samples.array[0])
    n, up = len(x), 16
    spec, z = np.fft.fft(x), np.zeros(len(x) * up, complex)
    z[: n // 2], z[-(n - n // 2):] = spec[: n // 2], spec[n // 2:]
    y = np.abs(np.fft.ifft(z)) * up
    t0, fs = rec.samples.start_time, rec.samples.sample_rate * up
    rd, rb = math.hypot(60.0, 10.0), math.hypot(60.0, 50.0)
    def at(two_way_m):
        i = int(round((two_way_m / 1500.0 - t0) * fs))
        return float(y[i - 40: i + 41].max())
    return at(2 * rd), at(rd + rb), at(2 * rb), rd, rb


@pytest.mark.parametrize("engine", ["numpy", "cpp"])
@pytest.mark.parametrize("name", ["rigid", "jensen_2011_chalk", "jensen_2011_moraine", "jensen_2011_limestone", "jensen_2011_basalt",
                                  "jensen_2011_sand", "medium_sand", "rock"])
def test_bottom_bounce_echo_in_a_record_is_the_sonar_equation(name, engine):
    """Peak = sqrt(2) 10^((SL + TS + sensitivity) / 20) x path gain, the path gain 1 / rd^2 (direct-direct), 2 |R| / (rd rb)
    (the two direct-bottom paths, equal and in phase) and |R|^2 / rb^2 (bottom-bottom), |R| = |bottom.reflection| at
    39.81 deg (itself held to the closed form above); no absorption. Measured within 0.003 dB (ours; held to 0.05 dB)."""
    if engine == "cpp":
        from gpusonar.sim import engine as sim_engine
        if not sim_engine.HAVE_CPP:
            pytest.skip("C++ simulator not built")
    dd, db, bb, rd, rb = _peaks(name, engine)
    g = math.atan2(50.0, 60.0)
    r = 1.0 if name == "rigid" else abs(complex(quiet(bottom.reflection, np.array([g]), **quiet(bottom.sediment_reflection, name))[0]))
    a0 = math.sqrt(2.0) * 10.0 ** ((SL_DB + SENS_DB) / 20.0)
    for got, want in ((dd, a0 / rd**2), (db, a0 * 2.0 * r / (rd * rb)), (bb, a0 * r * r / rb**2)):
        assert 20.0 * math.log10(got / want) == pytest.approx(0.0, abs=0.05), (name, engine, got, want)
