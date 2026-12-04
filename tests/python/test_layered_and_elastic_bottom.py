"""Oracle-free unit tests for N-layer fluid-sediment reflection/scattering (`sonar-3k1`) and acousto-elastic
shear conversion, P-wave transmission `W_pp(theta)`, inline Bellhop shear, `.brc` emission, ignored-shear
warnings, and `bellhopcxx` CLI invocation (`sonar-hpzg`).

Every test in this file runs unconditionally without `gfortran`, Acoustics-Toolbox binaries, or `pyram`.

Sources and repository status words (`docs/ASSUMPTIONS_AND_REFERENCES.md`, `docs/REFERENCES.md`):
- Recursive N-layer fluid input-impedance / Airy reflection: Olson & Jackson (2020), arXiv:2009.12420
  (`confirmed`) and Brekhovskikh & Lysanov (2003), *Fundamentals of Ocean Acoustics*, 3rd ed., Sec. 2.4
  (`via secondary`), evaluated in our non-singular homogeneous `(U, W)` pair form (`ours`) and conjugated into
  `exp(+i omega t)` (`TR 0702` Sec. 4.1 `confirmed`, `D-272`).
- Layered roughness perturbation and Stockhausen volume scattering: Jackson & Richardson (2007),
  *High-Frequency Seafloor Acoustics*, Eq. (13.26) (`confirmed`) and App. M Eqs. (M.36)-(M.47) (`confirmed`).
- Elastic half-space reflection & P/SV transmission: Jackson & Richardson (2007), Eqs. (9.34)-(9.42)
  (`confirmed`, after Brekhovskikh & Godin 1990 `via secondary`) and Brekhovskikh & Lysanov (2003), Sec. 4.2
  (`via secondary`); rationalised `W_pp(theta)`, `W_ps(theta)`, and flux check (`ours`).
"""

from __future__ import annotations

import math
import os
import stat
import sys
import warnings

import numpy as np
import pytest

from gpusonar.sim import (
    ImageSourceProvider,
    SedimentProvider,
    bottom,
    engine,
    make_provider,
    penetration,
    propagation,
    rayleigh_reflection,
)
from gpusonar import depthplan
from gpusonar.sim.bellhop import OceanEnvironment, find_bellhop, run_bellhop, write_brc, write_env
from gpusonar.sim.bellhop3d import _run as run_bellhop3d_cli, find_bellhop3d, write_env3d


C_WATER = 1500.0
BASALT = dict(speed=5000.0, density=2.7, attenuation=0.2, shear_speed=2500.0, shear_attenuation=1.0)
SAND = dict(speed=1700.0, density=1.95, attenuation=0.5)


def _solve_elastic_interface_3x3(grazing_rad: float, c_w: float, c_p: float, rho_ratio: float, alpha_p_db: float,
                                 c_s: float, alpha_s_db: float) -> tuple[complex, complex, complex]:
    """Independent 3x3 displacement-stress boundary solve (`ours`, directly from continuity of normal displacement
    u_z, tangential stress sigma_xz = 0, and normal stress sigma_zz = -P_water at z = 0 in J&R's `exp(-i omega t)`
    convention) returning `(R, W_pp, W_ps)` to cross-check the closed-form rationalised expressions."""
    db_fac = 40.0 * math.pi * math.log10(math.e)
    delta_p = alpha_p_db / db_fac
    delta_s = alpha_s_db / db_fac
    cp_c = c_p / (1.0 + 1j * delta_p)
    cs_c = c_s / (1.0 + 1j * delta_s)
    cg, sg = math.cos(grazing_rad), math.sin(grazing_rad)
    n_p = c_w / cp_c
    n_s = c_w / cs_c
    p = np.sqrt(n_p * n_p - cg * cg + 0j)
    if p.imag < 0.0:
        p = -p
    s = np.sqrt(n_s * n_s - cg * cg + 0j)
    if s.imag < 0.0:
        s = -s
    # Unknowns x = [R, V_wp^pot, V_wt^pot] with u = grad(phi) - curl(psi e_y) (J&R 9.41-9.42 sign) at k_w = 1:
    # 1) Normal displacement u_z continuous: sg (1 - R) = p V_wp - cg V_wt  ->  sg R + p V_wp - cg V_wt = sg
    # 2) Tangential stress sigma_xz = 0:  2 cg p V_wp + (s^2 - cg^2) V_wt = 0
    # 3) Normal stress sigma_zz = -P_w:  R + rho_ratio * cos(2 theta_t) V_wp + rho_ratio * (2 cg s / n_s^2) V_wt = -1
    cos2t = 2.0 * cg * cg / (n_s * n_s) - 1.0
    mat = np.array([
        [sg, p, -cg],
        [0.0, 2.0 * cg * p, s * s - cg * cg],
        [1.0, rho_ratio * cos2t, rho_ratio * 2.0 * cg * s / (n_s * n_s)],
    ], dtype=np.complex128)
    rhs = np.array([sg, 0.0, -1.0], dtype=np.complex128)
    r, v_wp, v_wt = np.linalg.solve(mat, rhs)
    return complex(r), complex(rho_ratio * v_wp), complex(rho_ratio * v_wt)


# --- 1. C++ vs Python layered_reflection parity (< 1e-14) -----------------------------------------------------------

@pytest.mark.parametrize("freq_hz", [750.0, 12000.0, 85000.0])
@pytest.mark.parametrize("basement", [SAND, BASALT], ids=["fluid_sand", "elastic_basalt"])
@pytest.mark.parametrize("convention", ["exp_plus_iwt", "legacy_d36"])
def test_cpp_and_python_layered_reflection_agree_to_1e_14(freq_hz, basement, convention):
    """`core.layered_reflection` == `propagation.layered_reflection` == `bottom.layered_reflection` to `< 1e-14`."""
    if not engine.HAVE_CPP:
        pytest.skip("C++ _gpusonar extension not built")
    grazing = np.radians(np.linspace(0.5, 89.5, 179))
    layers = [
        {"thickness_m": 0.35, "speed": 1525.0, "density": 1.35, "attenuation": 0.08},
        {"thickness_m": 1.40, "speed": 1640.0, "density": 1.80, "attenuation": 0.35},
    ]
    r_py = propagation.layered_reflection(
        grazing, freq_hz, C_WATER, layers, **basement, convention=convention
    )
    r_cpp = engine.call(
        "layered_reflection", grazing, freq_hz, C_WATER, layers,
        basement["speed"], basement["density"], basement["attenuation"], 1.0,
        basement.get("shear_speed", 0.0), basement.get("shear_attenuation", 0.0),
        convention == "legacy_d36",
    )
    assert np.max(np.abs(r_cpp - r_py)) < 1e-14

    db_wl = bottom.DB_PER_WAVELENGTH
    r_bot = bottom.layered_reflection(
        grazing, freq_hz, C_WATER, layers,
        rho=basement["density"], nu=basement["speed"] / C_WATER, delta=basement["attenuation"] / db_wl,
        nu_t=basement.get("shear_speed", 0.0) / C_WATER,
        delta_t=basement.get("shear_attenuation", 0.0) / db_wl,
    )
    expected_bot = r_bot if convention == "legacy_d36" else np.conj(r_bot)
    assert np.max(np.abs(r_py - expected_bot)) < 1e-14


@pytest.mark.parametrize("eng", ["numpy", "cpp"])
def test_image_source_provider_with_layered_bottom_matches_across_engines(eng):
    """`ImageSourceProvider` with opt-in `layers` agrees between C++ and NumPy engines to `< 1e-14`."""
    if eng == "cpp" and not engine.HAVE_CPP:
        pytest.skip("C++ _gpusonar extension not built")
    layers = [
        {"thickness_m": 0.5, "speed": 1540.0, "density": 1.45, "attenuation": 0.1},
        {"thickness_m": 1.8, "speed": 1680.0, "density": 1.9, "attenuation": 0.4},
    ]
    bot = dict(BASALT, layers=layers)
    prov = ImageSourceProvider(C_WATER, surface_z=0.0, bottom_z=40.0, max_order=3, bottom=bot, frequency=4000.0, engine=eng)
    ref = ImageSourceProvider(C_WATER, surface_z=0.0, bottom_z=40.0, max_order=3, bottom=bot, frequency=4000.0, engine="numpy")
    src = np.array([0.0, 0.0, 12.0])
    pts = np.array([[55.0, 10.0, 22.0], [120.0, -15.0, 31.0]])
    es = prov.eigenrays(src, pts)
    es_ref = ref.eigenrays(src, pts)
    assert np.max(np.abs(es.amplitude - es_ref.amplitude)) < 1e-14
    assert np.max(np.abs(es.delay - es_ref.delay)) < 1e-15


# --- 2. Analytical limits of N-layer recursion ----------------------------------------------------------------------

def test_zero_thickness_and_identical_layers_collapse_to_halfspace():
    """Zero-thickness layers and multi-layer stacks identical to the half-space collapse to `rayleigh_reflection`
    to `< 1e-13` across all angles (including the exact lossless critical angle where `p_j == 0`)."""
    crit_deg = math.degrees(math.acos(C_WATER / SAND["speed"]))
    grazing = np.radians(np.r_[np.linspace(0.5, 89.5, 90), crit_deg])

    # Zero-thickness layers over both fluid sand and elastic basalt
    for base in (SAND, BASALT):
        r_half = rayleigh_reflection(grazing, C_WATER, **base)
        zero_layers = [
            {"thickness_m": 0.0, "speed": 1530.0, "density": 1.3, "attenuation": 0.2},
            {"thickness_m": 0.0, "speed": 1900.0, "density": 2.2, "attenuation": 0.7},
        ]
        r_zero = propagation.layered_reflection(grazing, 15000.0, C_WATER, zero_layers, **base)
        assert np.max(np.abs(r_zero - r_half)) < 1e-14

    # 3 identical lossy layers over lossy fluid sand
    same_lossy = [{"thickness_m": d, **SAND} for d in (0.2, 0.9, 2.3)]
    r_same = propagation.layered_reflection(grazing, 10000.0, C_WATER, same_lossy, **SAND)
    assert np.max(np.abs(r_same - rayleigh_reflection(grazing, C_WATER, **SAND))) < 1e-13

    # 3 identical LOSSLESS layers evaluated right AT the exact critical angle (p_j == 0 -> non-singular!)
    lossless_sand = dict(speed=SAND["speed"], density=SAND["density"], attenuation=0.0)
    same_lossless = [{"thickness_m": d, **lossless_sand} for d in (0.3, 1.1, 2.7)]
    r_crit = propagation.layered_reflection(grazing, 10000.0, C_WATER, same_lossless, **lossless_sand)
    assert np.all(np.isfinite(r_crit))
    assert np.max(np.abs(r_crit - rayleigh_reflection(grazing, C_WATER, **lossless_sand))) < 1e-13


def test_quarter_wave_antireflection_and_half_wave_transparency():
    """Quarter-wave impedance-matching layer `d_1 = lambda_1 / (4 sin theta_1)` with `Z_1 = sqrt(Z_w Z_2)` gives
    `R = 0` (`< 1e-14`) at both normal and oblique incidence; half-wave layer `d_1 = lambda_1 / (2 sin theta_1)`
    is transparent (`R == R_basement` to `< 1e-13`)."""
    freq = 10000.0
    c2, rho2 = 2000.0, 2.25

    # 1) Normal incidence (grazing = 90 deg): Z_w = C_WATER, Z_2 = rho2 * c2 -> Z_1 = sqrt(Z_w * Z_2)
    c1 = 1750.0
    rho1 = math.sqrt(1.0 * C_WATER * rho2 * c2) / c1
    d_qw_90 = (c1 / freq) / 4.0
    r_qw_90 = propagation.layered_reflection(
        math.pi / 2.0, freq, C_WATER, [{"thickness_m": d_qw_90, "speed": c1, "density": rho1, "attenuation": 0.0}],
        speed=c2, density=rho2, attenuation=0.0,
    )
    assert abs(r_qw_90) < 1e-14

    # 2) Oblique incidence (grazing = 50 deg, above critical angle of both media):
    g0 = math.radians(50.0)
    sin_t2 = math.sqrt(1.0 - (c2 / C_WATER * math.cos(g0)) ** 2)
    sin_t1 = math.sqrt(1.0 - (c1 / C_WATER * math.cos(g0)) ** 2)
    z_w = C_WATER / math.sin(g0)
    z_2 = rho2 * c2 / sin_t2
    rho1_obl = math.sqrt(z_w * z_2) * sin_t1 / c1
    d_qw_obl = (c1 / freq) / (4.0 * sin_t1)
    r_qw_obl = propagation.layered_reflection(
        g0, freq, C_WATER, [{"thickness_m": d_qw_obl, "speed": c1, "density": rho1_obl, "attenuation": 0.0}],
        speed=c2, density=rho2, attenuation=0.0,
    )
    assert abs(r_qw_obl) < 1e-14

    # 3) Half-wave layer d_1 = lambda_1 / (2 sin theta_1): transparent, R == bare half-space
    d_hw_obl = 2.0 * d_qw_obl
    r_hw_obl = propagation.layered_reflection(
        g0, freq, C_WATER, [{"thickness_m": d_hw_obl, "speed": c1, "density": 1.6, "attenuation": 0.0}],
        speed=c2, density=rho2, attenuation=0.0,
    )
    r_bare = rayleigh_reflection(g0, C_WATER, speed=c2, density=rho2, attenuation=0.0)
    assert abs(r_hw_obl - r_bare) < 1e-13


def test_fluid_layer_over_elastic_basalt_converges_as_thickness_vanishes_and_absorbs_when_thick():
    """Fluid sediment veneer over oceanic basalt (`c_s = 2500 m/s`) approaches bare `elastic_reflection` smoothly as
    `thickness_m -> 0`, and approaches the fluid veneer's own half-space reflection when thick and lossy."""
    grazing = np.radians([10.0, 25.0, 35.0, 55.0, 80.0])
    r_bare = rayleigh_reflection(grazing, C_WATER, **BASALT)
    errs = []
    for d in (0.5, 0.05, 5e-3, 5e-4, 5e-6, 0.0):
        lyr = [{"thickness_m": d, "speed": 1560.0, "density": 1.5, "attenuation": 0.2}]
        r = propagation.layered_reflection(grazing, 4000.0, C_WATER, lyr, **BASALT)
        errs.append(float(np.max(np.abs(r - r_bare))))
    for earlier, later in zip(errs, errs[1:]):
        assert later <= earlier + 1e-15
    assert errs[-2] < 1e-3 and errs[-1] < 1e-14

    # Thick lossy layer (25 m at 20 kHz, 1.5 dB/wavelength -> > 500 wavelengths round-trip attenuation)
    veneer = dict(speed=1560.0, density=1.5, attenuation=1.5)
    r_thick = propagation.layered_reflection(
        grazing, 20000.0, C_WATER, [{"thickness_m": 25.0, **veneer}], **BASALT
    )
    assert np.max(np.abs(r_thick - rayleigh_reflection(grazing, C_WATER, **veneer))) < 1e-14

    # Guardrail (J&R 2007 p. 341): upper layers cannot carry shear_speed != 0
    with pytest.raises(ValueError, match="shear_speed"):
        propagation.layered_reflection(grazing, 4000.0, C_WATER, [{"thickness_m": 0.5, **BASALT}], **SAND)
    if engine.HAVE_CPP:
        with pytest.raises(ValueError, match="shear_speed"):
            engine.call("layered_reflection", grazing, 4000.0, C_WATER, [{"thickness_m": 0.5, **BASALT}],
                        SAND["speed"], SAND["density"], SAND["attenuation"])


def test_layered_scattering_collapses_and_captures_transition_layer():
    """`bottom.strength` with opt-in `layers` (J&R Eq. 13.26 + App. M M.36-M.47) collapses to half-space when
    `thickness_m == 0` or layer == basement, and reproduces the 3 cm transition-layer reflection shift."""
    par = bottom.sediment("medium_sand")
    angles = np.radians([15.0, 30.0, 45.0, 70.0])
    freq = 20000.0
    c_w = 1528.0

    # Zero-thickness and identical-layer collapse for roughness + volume strength
    s_base = bottom.strength(angles, angles, freq, c_w, **par)
    s_zero = bottom.strength(angles, angles, freq, c_w, **par,
                             layers=[{"thickness_m": 0.0, "rho": 1.3, "nu": 1.0, "delta": 0.005, "sigma2": 0.001}])
    s_same = bottom.strength(angles, angles, freq, c_w, **par,
                             layers=[{"thickness_m": 0.4, "rho": par["rho"], "nu": par["nu"],
                                      "delta": par["delta"], "sigma2": par["sigma2"]}])
    np.testing.assert_allclose(s_zero, s_base, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(s_same, s_base, rtol=1e-11, atol=1e-15)

    # J&R Note 03 Sec. 2.2.9 step check (`ours`): 3 cm homogeneous surficial layer (rho=1.3, nu=1.0) on medium sand
    # raises 20 kHz normal-incidence bottom loss from 8.6 dB to ~10.4 dB (> 1.7 dB step shift).
    loss_bare = -20.0 * math.log10(abs(bottom.reflection(math.pi / 2.0, par["rho"], par["nu"], par["delta"])))
    loss_step = -20.0 * math.log10(abs(bottom.reflection(
        math.pi / 2.0, par["rho"], par["nu"], par["delta"],
        layers=[{"thickness_m": 0.03, "rho": 1.3, "nu": 1.0, "delta": 0.0}],
        frequency=freq, sound_speed=c_w,
    )))
    assert loss_bare == pytest.approx(8.6, abs=0.15)
    assert loss_step > loss_bare + 1.7 and loss_step == pytest.approx(10.38, abs=0.1)


# --- 3. Elastic P/SV transmission (`W_pp`, `W_ps`) & energy conservation (`sonar-hpzg`) -----------------------------

def test_elastic_transmission_matches_3x3_boundary_solve_and_conserves_energy():
    """`elastic_p_transmission` (`W_pp`, J&R 9.41) and `elastic_sv_transmission` (`W_ps`, J&R 9.42) match the direct
    3x3 displacement-stress boundary solve to `< 1e-13`, match C++ to `< 1e-14`, reduce to `fluid_transmission` when
    `shear_speed == 0`, and satisfy `|R|^2 + F_p + F_s == 1` to `< 1e-13` in the lossless case."""
    grazing = np.radians(np.linspace(1.0, 89.5, 178))

    # 3x3 boundary check (lossy basalt)
    w_pp = penetration.elastic_p_transmission(grazing, C_WATER, **BASALT, convention="legacy_d36")
    w_ps = penetration.elastic_sv_transmission(grazing, C_WATER, **BASALT, convention="legacy_d36")
    r_el = rayleigh_reflection(grazing, C_WATER, **BASALT, convention="legacy_d36")
    for k in range(0, len(grazing), 7):
        r3, wpp3, wps3 = _solve_elastic_interface_3x3(
            float(grazing[k]), C_WATER, BASALT["speed"], BASALT["density"], BASALT["attenuation"],
            BASALT["shear_speed"], BASALT["shear_attenuation"],
        )
        assert abs(r_el[k] - r3) < 1e-13
        assert abs(w_pp[k] - wpp3) < 1e-13
        assert abs(w_ps[k] - wps3) < 1e-13

    if engine.HAVE_CPP:
        for conv in ("exp_plus_iwt", "legacy_d36"):
            leg = conv == "legacy_d36"
            cpp_pp = engine.call("elastic_p_transmission", grazing, C_WATER, BASALT["speed"], BASALT["density"],
                                 BASALT["attenuation"], 1.0, BASALT["shear_speed"], BASALT["shear_attenuation"], leg)
            cpp_ps = engine.call("elastic_sv_transmission", grazing, C_WATER, BASALT["speed"], BASALT["density"],
                                 BASALT["attenuation"], 1.0, BASALT["shear_speed"], BASALT["shear_attenuation"], leg)
            py_pp = penetration.elastic_p_transmission(grazing, C_WATER, **BASALT, convention=conv)
            py_ps = penetration.elastic_sv_transmission(grazing, C_WATER, **BASALT, convention=conv)
            assert np.max(np.abs(cpp_pp - py_pp)) < 1e-14
            assert np.max(np.abs(cpp_ps - py_ps) / np.maximum(1.0, np.abs(py_ps))) < 5e-15

    # Lossless energy conservation across all 3 angular regimes:
    # (a) sub-S & sub-P total reflection (< 36.87 deg), (b) leaky SV conversion (36.87..60 deg), (c) P+SV (> 60 deg)
    lossless_rock = dict(speed=3000.0, density=2.4, attenuation=0.0, shear_speed=1875.0, shear_attenuation=0.0)
    f_r, f_p, f_s = penetration.elastic_transmitted_fluxes(grazing, C_WATER, **lossless_rock)
    np.testing.assert_allclose(f_r + f_p + f_s, 1.0, atol=1e-13)
    # Between P critical (60 deg) and S critical (36.87 deg), P-wave flux is 0 while SV shear flux steals > 50% energy!
    mid = (grazing > math.radians(40.0)) & (grazing < math.radians(58.0))
    assert np.all(f_p[mid] == 0.0) and np.max(f_s[mid]) > 0.5
    # Above P critical (62..85 deg), shear conversion reduces transmitted P-wave flux below the fluid model
    above_p = (grazing > math.radians(62.0)) & (grazing < math.radians(85.0))
    _, f_p_fluid, _ = penetration.elastic_transmitted_fluxes(
        grazing, C_WATER, speed=3000.0, density=2.4, attenuation=0.0, shear_speed=0.0
    )
    assert np.all(f_p[above_p] < f_p_fluid[above_p])

    # shear_speed == 0 and normal incidence reduce identically to fluid_transmission
    w_zero = penetration.elastic_p_transmission(grazing, C_WATER, **SAND, shear_speed=0.0)
    assert np.max(np.abs(w_zero - propagation.fluid_transmission(grazing, C_WATER, **SAND))) < 1e-14
    w_norm = penetration.elastic_p_transmission(math.pi / 2.0, C_WATER, **BASALT)
    w_norm_fl = propagation.fluid_transmission(math.pi / 2.0, C_WATER, BASALT["speed"], BASALT["density"], BASALT["attenuation"])
    assert abs(w_norm - w_norm_fl) < 1e-14


@pytest.mark.parametrize("eng", ["numpy", "cpp"])
def test_sediment_provider_elastic_shear_reduces_buried_target_amplitude(eng):
    """`SedimentProvider(..., penetration='fluid', elastic_shear=True)` matches across C++ and NumPy (`< 1e-13`) and
    lowers oblique buried-target echo amplitude relative to a fluid bottom (`shear_speed = 0`) of the same `(c_p, rho)`."""
    if eng == "cpp" and not engine.HAVE_CPP:
        pytest.skip("C++ _gpusonar extension not built")
    # 1) Consolidated sandstone: c_p = 2600 m/s (P-critical 54.8 deg), c_s = 1550 m/s (S-critical 14.6 deg)
    stiff = dict(speed=2600.0, density=2.3, attenuation=0.25, shear_speed=1550.0, shear_attenuation=0.8)
    stiff_fluid = dict(speed=2600.0, density=2.3, attenuation=0.25)

    p_el = SedimentProvider(C_WATER, None, 10.0, penetration="fluid", bottom=stiff, frequency=15000.0,
                            elastic_shear=True, engine=eng)
    p_fl = SedimentProvider(C_WATER, None, 10.0, penetration="fluid", bottom=stiff_fluid, frequency=15000.0,
                            elastic_shear=False, engine=eng)
    p_el_np = SedimentProvider(C_WATER, None, 10.0, penetration="fluid", bottom=stiff, frequency=15000.0,
                               elastic_shear=True, engine="numpy")

    src = np.array([0.0, 0.0, 2.0])
    # Point 0: supercritical refracted P-wave (~66 deg water grazing > 54.8 deg); Point 1: subcritical (~15 deg)
    pts = np.array([[4.5, 0.0, 10.6], [35.0, 0.0, 10.6]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        es_el = p_el.eigenrays(src, pts)
        es_fl = p_fl.eigenrays(src, pts)
        es_np = p_el_np.eigenrays(src, pts)

    assert np.max(np.abs(es_el.amplitude - es_np.amplitude)) < 1e-13
    # Oblique supercritical P-wave amplitude is reduced (~14% one-way, ~26% intensity) when SV conversion steals energy
    assert abs(es_el.amplitude[0, 0]) < 0.88 * abs(es_fl.amplitude[0, 0])

    # 2) Oceanic basalt (`BASALT`, c_p = 5000, c_s = 2500): between P-critical (72.5 deg) and S-critical (53.1 deg),
    # SV conversion steals > 60% of the P-wave amplitude (`|es_el| < 0.40 * |es_fl|`)
    b_el = SedimentProvider(C_WATER, None, 10.0, penetration="fluid", bottom=BASALT, frequency=15000.0,
                            elastic_shear=True, engine=eng)
    b_fl = SedimentProvider(C_WATER, None, 10.0, penetration="fluid",
                            bottom=dict(speed=BASALT["speed"], density=BASALT["density"], attenuation=BASALT["attenuation"]),
                            frequency=15000.0, elastic_shear=False, engine=eng)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        eb_el = b_el.eigenrays(src, np.array([[5.0, 0.0, 10.6]]))
        eb_fl = b_fl.eigenrays(src, np.array([[5.0, 0.0, 10.6]]))
    assert abs(eb_el.amplitude[0, 0]) < 0.40 * abs(eb_fl.amplitude[0, 0])


# --- 4. Inline shear in Bellhop / Bellhop3D, `.brc` writer, UserWarnings & `bellhopcxx` ----------------------------

def test_inline_bottom_shear_and_brc_writer_in_bellhop_and_bellhop3d(tmp_path):
    """Inline `bottom` dicts pass `(shear_speed, shear_attenuation)` into Bellhop and Bellhop3D `'A'`/`'A~'` lines;
    opt-in `layers` / `brc=True` emits `'F'`/`'F~'` and unwrapped `exp(+i omega t)` `<root>.brc`."""
    env_inline = OceanEnvironment(depth=80.0, sound_speed=C_WATER, bottom=dict(BASALT))
    assert env_inline.bottom_shear_speed == BASALT["shear_speed"]
    assert env_inline.bottom_shear_attenuation == BASALT["shear_attenuation"]
    env_path = tmp_path / "inline.env"
    write_env(str(env_path), env_inline, 3000.0, 20.0, [40.0], [200.0])
    lines = env_path.read_text().splitlines()
    assert lines[lines.index("'A' 0.0") + 1] == " 80.0000  5000.0000 2500.0000 2.7000 0.2000 1.0000 /"

    # Bellhop3D inline dict with shear
    env3d_path = tmp_path / "inline3d.env"
    write_env3d(
        str(env3d_path), frequency=3000.0, profile=([0.0, 80.0], [C_WATER, C_WATER]), depth=80.0,
        bottom=dict(BASALT), source_depth=20.0, receiver_depths=[40.0], ranges=[200.0], bearings_deg=[0.0],
        run_type="a", mode="3", n_alpha=11, alpha_deg=(-10.0, 10.0), n_beta=3, beta_deg=(-1.0, 1.0), box_km=(1.0, 1.0),
    )
    assert " 80.0000  5000.0000 2500.0000 2.7000 0.2000 1.0000 /" in env3d_path.read_text().splitlines()

    # Layered .brc emission
    env_layered = OceanEnvironment(
        depth=80.0, sound_speed=C_WATER,
        bottom=dict(BASALT, layers=[{"thickness_m": 1.2, **SAND}], brc_angles=181),
    )
    lay_env_path = tmp_path / "layered.env"
    write_env(str(lay_env_path), env_layered, 2500.0, 20.0, [40.0], [200.0])
    lay_lines = lay_env_path.read_text().splitlines()
    assert "'F' 0.0" in lay_lines and "'A' 0.0" not in lay_lines
    brc_rows = np.loadtxt(tmp_path / "layered.brc", skiprows=1)
    assert brc_rows.shape == (181, 3)
    assert brc_rows[0, 0] == pytest.approx(0.0) and brc_rows[-1, 0] == pytest.approx(90.0)
    # At 0 deg grazing, R = -1 -> phase is +180 deg (or -180 deg unwrapped consistently to 90 deg)
    r_expected = propagation.layered_reflection(
        np.radians(brc_rows[:, 0]), 2500.0, C_WATER, [{"thickness_m": 1.2, **SAND}], **BASALT
    )
    reconstructed = brc_rows[:, 1] * np.exp(1j * np.radians(brc_rows[:, 2]))
    np.testing.assert_allclose(reconstructed, r_expected, rtol=1e-6, atol=1e-7)


def test_ignored_shear_speed_emits_clear_user_warnings():
    """Hand-written options specifying `shear_speed > 0` on modes that ignore shear emit `UserWarning`s."""
    with pytest.warns(UserWarning, match="free_field.*shear_speed"):
        make_provider("free_field", C_WATER, {"bottom": dict(BASALT)})

    with pytest.warns(UserWarning, match="image_source.*bottom_z is None"):
        ImageSourceProvider(C_WATER, surface_z=0.0, bottom_z=None, bottom=dict(BASALT))

    with pytest.warns(UserWarning, match="elastic_shear=True"):
        SedimentProvider(C_WATER, None, 10.0, penetration="fluid", bottom=dict(BASALT), frequency=10000.0)

    with pytest.warns(UserWarning, match="elastic=False"):
        OceanEnvironment(depth=60.0, sound_speed=C_WATER, bottom=dict(BASALT), elastic=False)

    with pytest.warns(UserWarning, match="water_depth_m is None"):
        depthplan.layer_of({"name": "deep", "water_depth_m": None, "bottom": dict(BASALT)})


def test_bellhopcxx_cli_discovery_and_flag_fallback(tmp_path, monkeypatch):
    """`GPUSONAR_BELLHOP` / `GPUSONAR_BELLHOP3D` pointing to `bellhopcxx` invokes 2-D (`-2` fallback) and 3-D (`-3`),
    each with bellhopcxx's default arguments `-1 -mem=1GB` before the flag (sonar-vuey: one thread, so that it joins
    arrival pairs as Fortran does; before, it ran with no arguments, multi-threaded, and this fake looked at argv[1])."""
    fake_cxx = tmp_path / "bellhopcxx"
    log_file = tmp_path / "invocations.log"
    fake_cxx.write_text(
        f"#!{sys.executable}\n"   # the real interpreter: a Nix build sandbox has no /usr/bin/env
       
        "import pathlib, sys\n"
        f"log = pathlib.Path({str(log_file)!r})\n"
        "with log.open('a') as f:\n"
        "    f.write(' '.join(sys.argv[1:]) + '\\n')\n"
        "# Require explicit -2 or -3 flag so both fallback/flag paths are exercised!\n"
        "if sys.argv[-2:-1] == ['-2']:\n"
        "    root = sys.argv[-1]\n"
        "    pathlib.Path(root + '.arr').write_text(\n"
        "        \"'2D'\\n1000.0\\n1 10.0\\n1 20.0\\n1 100.0\\n1\\n1\\n0.0099 0.0 0.067 0.0 5.7 5.7 0 0\\n\"\n"
        "    )\n"
        "    sys.exit(0)\n"
        "if sys.argv[-2:-1] == ['-3']:\n"
        "    root = sys.argv[-1]\n"
        "    pathlib.Path(root + '.arr').write_text('ok')\n"
        "    sys.exit(0)\n"
        "sys.exit(2)\n",
        encoding="utf-8",
    )
    fake_cxx.chmod(fake_cxx.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("GPUSONAR_BELLHOP", str(fake_cxx))
    monkeypatch.delenv("GPUSONAR_BELLHOP3D", raising=False)
    monkeypatch.delenv("GPUSONAR_BHC_ARGS", raising=False)

    assert find_bellhop() == str(fake_cxx)
    assert find_bellhop3d() == str(fake_cxx)

    env = OceanEnvironment(depth=50.0, sound_speed=C_WATER, bottom=dict(SAND))
    arr = run_bellhop(env, 1000.0, 10.0, [20.0], [100.0])
    assert abs(arr.amplitude[0][0][0] - 0.0099) < 1e-9

    run3d_dir = tmp_path / "run3d"
    run3d_dir.mkdir()
    run_bellhop3d_cli(str(fake_cxx), str(run3d_dir), 10.0)

    calls = log_file.read_text().splitlines()
    assert calls == ["-1 -mem=1GB run", "-1 -mem=1GB -2 run", "-1 -mem=1GB -3 run"]
