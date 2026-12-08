"""Building an environment in Python equals loading the same one from YAML (gpusonar/envbuild.py; sonar-z5oc).

Sources: the YAML files of configs/environments/ and configs/builds/environments/ (the equality is the test); Medwin
(1975) as printed in Jackson and Richardson (2007) eq. (4.26) (via secondary); the Acoustics Toolbox file-format pages
(EnvironmentalFile.htm, ATI_BTY_File.htm) for the Bellhop option letters and the .ati / long .bty layout.
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pytest

from gpusonar import acoustics
from gpusonar import envbuild as eb
from gpusonar import environment as E
from gpusonar.sim import bottom as bottom_model
from gpusonar.sim.bellhop import OceanEnvironment, munk_profile, write_env


def _same_resolved(a, b):
    ra, rb = E.resolve(E.load(a) if isinstance(a, (str, dict)) else a, strict=True), E.resolve(E.load(b), strict=True)
    assert set(ra) == set(rb), (sorted(set(ra) ^ set(rb)))
    for k in ra:
        assert E._same(ra[k], rb[k]), (k, ra[k], rb[k])


def test_python_built_equals_yaml_list_entries_field_for_field():
    _same_resolved(eb.build("slope_1000m_silt_profile", title="1000 m over silt with a thermocline (the flank_env_deep_silt_1000m scenario's profile), Bellhop",
                            water_depth_m=1000.0, bottom=eb.bottom_numbers(1575.0, 1.7, 1.0),
                            water=eb.pairs([0.0, 50.0, 200.0, 600.0, 1000.0], [1510.0, 1509.0, 1492.0, 1486.0, 1492.0]),
                            wind_speed_m_s=5.0, bottom_scattering={"model": "lambert", "mu_db": -30.0}),
                   "slope_1000m_silt_profile")
    _same_resolved(eb.build("deep_no_bottom_return_sea_state_5", title="Non-ducting, sea state 5 (12.6 m/s wind), bubble loss by the apl_1994 law",
                            sea_state=5, bubble_model="apl_1994"), "deep_no_bottom_return_sea_state_5")


def test_python_built_with_a_base_equals_the_yaml_file():
    _same_resolved(eb.build("shelf_100m_sand_12c", title="100 m shelf over sand, 12 deg C, 5 m/s wind", base="shelf_100m_sand",
                            temperature_c=12.0, salinity_psu=35.0, shipping=0.5), "shelf_100m_sand_12c")


def test_a_scenario_on_a_python_environment_is_the_yaml_scenario():
    from gpusonar.config import load_scenario_config
    env = eb.build("pool_20c_fresh", base="pool_20c_fresh", absorption="none", water_depth_m=1.684)   # the pool floor (D-352)
    got, want = eb.scenario(env, "rail_cylinder_glint"), load_scenario_config("rail_cylinder_glint")
    assert got["environment"] == want["environment"]
    assert {k: v for k, v in got.items() if k != "environment"} == {k: v for k, v in want.items() if k != "environment"}


def test_build_refuses_what_the_yaml_path_refuses():
    with pytest.raises(E.EnvironmentError, match="needs water_depth_m"):
        eb.build("x", bottom="clay")
    with pytest.raises(E.EnvironmentError, match="unknown field"):
        eb.build("x", water_depht_m=10.0)


def test_munk_factory_is_the_yaml_family_and_the_bellhop_profile():
    env = eb.build("m", water_depth_m=5000.0, water=eb.munk(), bottom="clay")
    z, c = E.profile_arrays(env)
    zm, cm = munk_profile(5000.0)
    assert np.allclose(z, zm) and np.allclose(c, cm)
    assert eb.munk()["profile"]["family"] == "munk"


def test_profiles_from_temperature_and_salinity_by_formula():
    z, t, s = [0.0, 100.0], [10.0, 5.0], [35.0, 34.5]
    mk = eb.from_temperature_salinity(z, t, s, "mackenzie")["profile"]["speed_m_s"]
    assert mk == pytest.approx([acoustics.sound_speed(10.0, 35.0, 0.0), acoustics.sound_speed(5.0, 34.5, 100.0)], abs=1e-9)
    from gpusonar.environment_feeds import seawater_sound_speed
    te = eb.from_temperature_salinity(z, t, s, "teos10_poly")["profile"]["speed_m_s"]
    assert te == pytest.approx(list(seawater_sound_speed(np.array(t), np.array(s), np.array(z), equation="teos10_poly")), abs=1e-9)
    # Medwin (1975), J&R eq. (4.26): 1449.2 + 46 - 5.5 + 0.29 = 1489.99 at 10 deg C, 35 PSU, 0 m (arithmetic)
    assert eb.medwin_sound_speed(10.0, 35.0, 0.0) == pytest.approx(1489.99, abs=1e-9)
    # its stated agreement with Chen-Millero is 1 m/s; with Mackenzie at the same point (computed) it is closer still
    assert abs(eb.medwin_sound_speed(10.0, 35.0, 0.0) - acoustics.sound_speed(10.0, 35.0, 0.0)) < 1.0
    # An unknown formula is refused. Before sonar-zbnm this line asserted that Del Grosso was refused, and before
    # sonar-z25q that Chen-Millero was (its papers were then not read; it is in now: test_sound_speed_chen_millero.py).
    with pytest.raises(ValueError, match="formula"):
        eb.sound_speed(10.0, formula="unesco_1983")
    assert eb.sound_speed(10.0, 35.0, 0.0, formula="chen_millero") == pytest.approx(1489.832, abs=5e-4)


def test_del_grosso_as_printed_and_against_teos10():
    """Del Grosso (1974), J&R (B.5) (sonar-zbnm). (a) At 0 deg C, 0 PSU, P = 0 the polynomial is its constant 1402.392
    (arithmetic of the print). (b) With P as sea (gauge) pressure, the default: within 0.06 m/s of the tree's TEOS-10
    75-term polynomial at 10 deg C, 35 PSU, 0-1000 m (measured: 0.010-0.038 m/s) and within 0.4 m/s of Mackenzie (J&R
    notes: 0.39). (c) With the printed "absolute" pressure every value is one atmosphere's worth higher: 0.15-0.17 m/s
    over 0-1000 m (measured 0.127-0.157 m/s from TEOS-10), which is outside J&R's own "< 0.1 m/s" from the
    thermodynamic equations in shallow water: why gauge is the default (ours; the module docstring)."""
    from gpusonar.environment_feeds import seawater_sound_speed
    assert eb.del_grosso_sound_speed(0.0, 0.0, 0.0) == 1402.392
    z = np.array([0.0, 100.0, 250.0, 500.0, 750.0, 1000.0])
    dg = eb.sound_speed(np.full_like(z, 10.0), 35.0, z, formula="del_grosso")
    te = np.asarray(seawater_sound_speed(np.full_like(z, 10.0), np.full_like(z, 35.0), z, equation="teos10_poly"))
    assert np.max(np.abs(dg - te)) < 0.06, dg - te
    assert np.max(np.abs(dg - np.array([acoustics.sound_speed(10.0, 35.0, d) for d in z]))) < 0.4
    absolute = eb.sound_speed(np.full_like(z, 10.0), 35.0, z, formula="del_grosso", del_grosso_pressure="absolute")
    assert np.all((absolute - dg > 0.15) & (absolute - dg < 0.17)), absolute - dg
    assert np.min(np.abs(absolute - te)) > 0.1
    prof = eb.from_temperature_salinity([0.0, 500.0], [10.0, 10.0], [35.0, 35.0], "del_grosso")["profile"]["speed_m_s"]
    assert prof == pytest.approx([dg[0], dg[3]], abs=1e-12)
    with pytest.raises(ValueError, match="del_grosso_pressure"):
        eb.sound_speed(10.0, formula="del_grosso", del_grosso_pressure="bar")


def test_vacuum_and_rigid_reflect_exactly_minus_and_plus_one():
    """sonar-zbnm: the ideal-boundary rows. R = -1.0 / +1.0 exactly at every angle (bottom.named_reflection), the
    catalogue names them, and the image-source tier takes {sediment: vacuum} as its constant bottom coefficient on both
    engines (the same eigenrays as bottom_coefficient = -1, to the bit on each engine)."""
    from gpusonar.sim.propagation import ImageSourceProvider
    g = np.radians(np.linspace(0.0, 90.0, 19))
    assert np.all(bottom_model.named_reflection(g, "vacuum") == -1.0)
    assert np.all(bottom_model.named_reflection(g, "rigid") == 1.0)
    assert bottom_model.named_reflection(0.3, "vacuum") == complex(-1.0)
    assert eb.seabed_parameters("vacuum")["reflection_coefficient"] == -1.0
    assert eb.seabed_parameters("rigid")["reflection_coefficient"] == 1.0
    # a sediment row is the Rayleigh coefficient, as before
    sand = bottom_model.sediment_reflection("medium_sand")
    assert np.array_equal(bottom_model.named_reflection(g, "medium_sand"), bottom_model.reflection(g, **sand))
    pts = np.array([[50.0, 0.0, 20.0], [120.0, 5.0, 12.0]])
    for engine in ("numpy", "cpp"):
        for row, coef in (("vacuum", -1.0), ("rigid", 1.0)):
            try:
                a = ImageSourceProvider(1500.0, 0.0, 30.0, bottom={"sediment": row}, max_order=4, engine=engine).eigenrays([0.0, 0.0, 10.0], pts)
            except Exception as exc:                     # the C++ engine not built: the NumPy one is the check
                if engine == "cpp" and type(exc).__name__ == "EngineUnavailable":
                    continue
                raise
            b = ImageSourceProvider(1500.0, 0.0, 30.0, bottom_coefficient=coef, max_order=4, engine=engine).eigenrays([0.0, 0.0, 10.0], pts)
            assert np.array_equal(a.amplitude, b.amplitude) and np.array_equal(a.delay, b.delay), (engine, row)
    with pytest.raises(ValueError, match="ideal boundary"):
        ImageSourceProvider(1500.0, 0.0, 30.0, bottom={"sediment": "vacuum", "attenuation": 0.5}, max_order=2)


def test_sample_profile_interpolations():
    z, c = np.array([0.0, 30.0, 60.0, 100.0]), np.array([1520.0, 1515.0, 1490.0, 1495.0])
    q = np.linspace(0.0, 100.0, 101)
    for how in eb.INTERPOLATIONS:
        assert np.allclose(eb.sample_profile(z, c, z, how), c), how      # every form passes through the points
    n2 = eb.sample_profile(z, c, q, "n2linear")
    assert np.allclose(np.interp(q, z, 1.0 / c**2), 1.0 / n2**2)          # linear in 1/c^2
    p = eb.sample_profile(z, c, q, "pchip")
    seg = (q >= 30.0) & (q <= 60.0)
    assert np.all(np.diff(p[seg]) <= 1e-12)                                # PCHIP keeps a monotone segment monotone
    with pytest.raises(ValueError):
        eb.sample_profile(z, c, q, "akima")


def test_by_range_and_stacked_casts():
    casts = [(0.0, [0.0, 50.0, 100.0], [1500.0, 1495.0, 1490.0]), (5000.0, [0.0, 25.0, 100.0], [1505.0, 1500.0, 1491.0])]
    w = eb.stacked_casts(casts)
    env = eb.build("rd", water_depth_m=100.0, water=w, bottom="clay")
    r, z, c = E.profile_sections(env)
    assert r == [0.0, 5000.0] and z == [0.0, 25.0, 50.0, 100.0]
    assert c[1][1] == pytest.approx(1500.0) and c[0][1] == pytest.approx(1497.5)
    with pytest.raises(ValueError, match="nothing is extended"):
        eb.stacked_casts([(0.0, [0.0, 50.0], [1500.0, 1495.0]), (100.0, [0.0, 100.0], [1500.0, 1490.0])])
    with pytest.raises(ValueError):
        eb.by_range([0.0, 1.0], [0.0, 10.0], [[1500.0, 1500.0]])


def test_seabed_catalogue_maps_onto_the_table_and_refuses_unsourced_names():
    for name, row in eb.SEABED_CATALOGUE.items():
        if row is None:
            with pytest.raises(KeyError, match="no row"):
                eb.seabed(name)
            continue
        assert eb.seabed(name) == row
        par = eb.seabed_parameters(name, 1500.0)
        if bottom_model.boundary_coefficient(row) is not None:     # vacuum, rigid (sonar-zbnm): no half-space
            assert par["reflection_coefficient"] == bottom_model.boundary_coefficient(row) and par["source"]
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            half = bottom_model.halfspace(row, 1500.0)
        assert all(par[k] == pytest.approx(v) for k, v in half.items())
        assert par["status"] in ("confirmed", "unconfirmed") and par["source"]
    assert eb.seabed("fine_sand") == "fine_sand"                          # any row of the table
    assert eb.seabed_parameters("basalt")["shear_speed"] == pytest.approx(2500.0)


def test_handoff_to_the_tiers_is_the_scenario_layers():
    env = eb.build("s", water_depth_m=40.0, water=eb.isovelocity(1500.0), bottom=eb.seabed("sand"), wind_speed_m_s=5.0)
    assert eb.propagation_options(env, "image_source") == {"bottom_z": 40.0, "bottom": {"sediment": "medium_sand"}}
    oc = eb.ocean(env)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        half = bottom_model.halfspace("medium_sand", 1500.0)
    assert oc.depth == 40.0 and oc.bottom_speed == pytest.approx(half["speed"]) and oc.sediment_name == "medium_sand"
    oc2 = eb.ocean(env, bathymetry=[[0.0, 40.0], [1000.0, 60.0]], ssp_interpolation="pchip")
    assert oc2.depth == 60.0 and oc2.ssp_interpolation == "P"


def test_rough_surface_from_wind_has_the_asked_height():
    x = np.linspace(0.0, 20000.0, 40001)
    h = eb.rough_surface(10.0, x, seed=3, significant_height_m=2.0)
    assert np.sqrt(np.mean(h**2)) == pytest.approx(0.5, rel=0.08)           # H_s / 4
    h0 = eb.rough_surface(10.0, x, seed=3)
    assert np.sqrt(np.mean(h0**2)) == pytest.approx(acoustics.rms_wave_height(10.0), rel=0.15)   # the PM height, sampled 0.6-5 x peak


def _write(tmp_path, **kw):
    env = OceanEnvironment(depth=100.0, sound_speed=1500.0, bottom_speed=1650.0, bottom_density=1.9, bottom_attenuation=0.8, **kw)
    write_env(str(tmp_path / "run.env"), env, 1000.0, 20.0, [30.0], [500.0, 1000.0])
    return (tmp_path / "run.env").read_text().splitlines()


def test_bellhop_options_default_file_is_unchanged_and_opt_ins_are_written(tmp_path):
    lines = _write(tmp_path)
    assert lines[3] == "'CVW'" and not (tmp_path / "run.ati").exists()
    assert _write(tmp_path, ssp_interpolation="P")[3] == "'PVW'"
    lines = _write(tmp_path, altimetry=[[0.0, 0.0], [500.0, 1.0], [1000.0, 0.5]])
    assert lines[3] == "'CVW ~'"
    ati = (tmp_path / "run.ati").read_text().split("\n")
    assert ati[0] == "'L'" and int(ati[1]) == 5 and ati[3].split() == ["0.000000", "0.0000"]
    env = OceanEnvironment(depth=100.0, sound_speed=1500.0, bottom_speed=1650.0, bottom_density=1.9, bottom_attenuation=0.8,
                           bathymetry=[[0.0, 80.0], [1000.0, 100.0]], geoacoustics_by_range=["clay", {"speed": 1700.0, "density": 2.0, "attenuation": 0.5}])
    write_env(str(tmp_path / "rd.env"), env, 1000.0, 20.0, [30.0], [500.0])
    bty = (tmp_path / "rd.bty").read_text().split("\n")
    assert bty[0] == "'LL'" and len(bty[2].split()) == 7 and bty[-2].split()[2] == "1700.0000"
    with pytest.raises(ValueError, match="one bottom per bathymetry point"):
        OceanEnvironment(depth=100.0, sound_speed=1500.0, sediment="clay", geoacoustics_by_range=["clay"])
    with pytest.raises(ValueError, match="0 <= z < depth"):
        OceanEnvironment(depth=100.0, sound_speed=1500.0, sediment="clay", altimetry=[[0.0, -0.5], [10.0, 0.0]])
    with pytest.raises(ValueError, match="ssp_interpolation"):
        OceanEnvironment(depth=100.0, sound_speed=1500.0, sediment="clay", ssp_interpolation="X")


@pytest.mark.skipif(__import__("gpusonar.sim.bellhop", fromlist=["find_bellhop"]).find_bellhop() is None, reason="needs Bellhop (GPUSONAR_BELLHOP)")
def test_bellhop_runs_the_opt_ins_and_a_flat_altimetry_changes_nothing():
    from gpusonar.sim.bellhop import run_bellhop
    env = eb.build("s", water_depth_m=60.0, water=eb.pairs([0.0, 20.0, 60.0], [1510.0, 1500.0, 1495.0]), bottom=eb.seabed("sand"))
    r, z = np.array([500.0, 1000.0, 2000.0]), np.array([20.0, 40.0])
    base = run_bellhop(eb.ocean(env), 1000.0, 15.0, z, r).transmission_loss()
    flat = run_bellhop(eb.ocean(env, altimetry=[[0.0, 0.0], [3000.0, 0.0]]), 1000.0, 15.0, z, r).transmission_loss()
    assert np.allclose(base, flat, atol=0.05)
    pchip = run_bellhop(eb.ocean(env, ssp_interpolation="pchip"), 1000.0, 15.0, z, r).transmission_loss()
    assert np.all(np.isfinite(pchip))
    rd = run_bellhop(eb.ocean(env, bathymetry=[[0.0, 60.0], [3000.0, 60.0]], geoacoustics_by_range=["medium_sand", "medium_sand"]), 1000.0, 15.0, z, r).transmission_loss()
    assert np.all(np.isfinite(rd))
