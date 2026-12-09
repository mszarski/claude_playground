"""Clean-room ocean climatology, hydrographic CTD cast, bathymetry, and crustal feed loaders,
plus live multi-ping CTD cast blending (`cast_anchor_local`, `sonar-cbu9` & `sonar-mhu8`).

Implemented clean-room from primary open-access equations and official public file schemas
(no GPL/copyleft code read or copied):

- Mackenzie (1981), *J. Acoust. Soc. Am.* 70, 807-812 (`gpusonar.acoustics.sound_speed`).
- Roquet, Madec, McDougall and Barker (2015), *Ocean Modelling* 90, 29-43: the 75-term specific
  volume polynomial `v_75(S_A, CT, p)` (`via secondary` through the GSW documentation, whose Table K.1
  the coefficients were transcribed from; the paper itself not opened). The 2010 TEOS-10 Manual (IOC,
  SCOR and IAPSO, UNESCO Manuals and Guides No. 56; Secs. 2.5, 2.17, 3.3, App. A.30) predates the
  75-term expression: crediting it to the Manual's App. K, as these notes did before 2026-12-03, is
  `unconfirmed` (D-315, docs/REFERENCES.md). Held to the six official GSW check vectors to 7e-13 m/s (`ours`).
- Saunders (1981), *J. Phys. Oceanogr.* 11, 573-574: depth-pressure quadratic relation (`confirmed`).
- Millero, Perron and Desnoyers (1973) / UNESCO (1983, Fofonoff and Millard; Gill 1982 App. 3):
  zero-pressure heat capacity integral normalized by TEOS-10 Eq. (3.3.2) (`via secondary` / `ours`).
- Francois and Garrison (1982), *J. Acoust. Soc. Am.* 72, 896-907 and 1879-1890: seawater
  absorption with site pH (`gpusonar.acoustics.absorption_francois_garrison`, `confirmed` in J&R App. B).
- Hamilton (1980), *J. Acoust. Soc. Am.* 68, 1313-1340, Hamilton and Bachman (1982),
  *J. Acoust. Soc. Am.* 72, 1891-1904, and Jackson and Richardson (2007, Ch. 5 & Ch. 11):
  continental-terrace (`<= 200 m`) vs abyssal (`> 200 m`) physiographic provinces and regressions.
- Laske, Masters, Ma and Pasyanos (2013), *Geophys. Res. Abstr.* 15, EGU2013-2658 (`CRUST1.0`
  global 1x1 deg 8-layer crustal model, `confirmed`).
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import math
import os
import pathlib
import tempfile
import urllib.parse
import urllib.request
from typing import Any

import numpy as np
import yaml

from . import acoustics
from .config import _Loader
from .sim import bathymetry as bathymetry_model
from .sim import bottom as bottom_model

# --- Geodetic & oceanographic constants (confirmed primary definitions) ------------------------------

EARTH_MEAN_RADIUS_KM = 6371.0088
WGS84_A_M = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)

TEOS10_SSO_G_KG = 35.16504
TEOS10_UPS_G_KG = TEOS10_SSO_G_KG / 35.0
TEOS10_SAU_G_KG = 40.0 * TEOS10_SSO_G_KG / 35.0
TEOS10_CTU_C = 40.0
TEOS10_PU_DBAR = 1.0e4
TEOS10_CP0_J_KG_K = 3991.86795711963
ARGO_EPOCH_UTC = dt.datetime(1950, 1, 1, tzinfo=dt.timezone.utc)
SHELF_BREAK_DEPTH_M = 200.0
ABYSSAL_PLAIN_DEPTH_M = 3000.0

# Roquet, Madec, McDougall and Barker (2015), Ocean Modelling 90, 29-43 (via secondary: coefficients transcribed
# from Table K.1 of the GSW documentation's specvol.pdf; the 2010 TEOS-10 Manual predates the 75-term expression,
# so "IOC et al. 2010, App. K, confirmed", as written here before 2026-12-03, is withdrawn, D-315). Held to
# 6.8e-13 m/s against all six official gsw_sound_speed check vectors (ours).
_ROQUET_V75: tuple[tuple[int, int, int, float], ...] = (
    (0, 0, 0, 1.0769995862e-3),
    (1, 0, 0, -3.1038981976e-4),
    (2, 0, 0, 6.6928067038e-4),
    (3, 0, 0, -8.5047933937e-4),
    (4, 0, 0, 5.8086069943e-4),
    (5, 0, 0, -2.1092370507e-4),
    (6, 0, 0, 3.1932457305e-5),
    (0, 1, 0, -1.5649734675e-5),
    (1, 1, 0, 3.5009599764e-5),
    (2, 1, 0, -4.3592678561e-5),
    (3, 1, 0, 3.4532461828e-5),
    (4, 1, 0, -1.1959409788e-5),
    (5, 1, 0, 1.3864594581e-6),
    (0, 2, 0, 2.7762106484e-5),
    (1, 2, 0, -3.7435842344e-5),
    (2, 2, 0, 3.5907822760e-5),
    (3, 2, 0, -1.8698584187e-5),
    (4, 2, 0, 3.8595339244e-6),
    (0, 3, 0, -1.6521159259e-5),
    (1, 3, 0, 2.4141479483e-5),
    (2, 3, 0, -1.4353633048e-5),
    (3, 3, 0, 2.2863324556e-6),
    (0, 4, 0, 6.9111322702e-6),
    (1, 4, 0, -8.7595873154e-6),
    (2, 4, 0, 4.3703680598e-6),
    (0, 5, 0, -8.0539615540e-7),
    (1, 5, 0, -3.3052758900e-7),
    (0, 6, 0, 2.0543094268e-7),
    (0, 0, 1, -6.0799143809e-5),
    (1, 0, 1, 2.4262468747e-5),
    (2, 0, 1, -3.4792460974e-5),
    (3, 0, 1, 3.7470777305e-5),
    (4, 0, 1, -1.7322218612e-5),
    (5, 0, 1, 3.0927427253e-6),
    (0, 1, 1, 1.8505765429e-5),
    (1, 1, 1, -9.5677088156e-6),
    (2, 1, 1, 1.1100834765e-5),
    (3, 1, 1, -9.8447117844e-6),
    (4, 1, 1, 2.5909225260e-6),
    (0, 2, 1, -1.1716606853e-5),
    (1, 2, 1, -2.3678308361e-7),
    (2, 2, 1, 2.9283346295e-6),
    (3, 2, 1, -4.8826139200e-7),
    (0, 3, 1, 7.9279656173e-6),
    (1, 3, 1, -3.4558773655e-6),
    (2, 3, 1, 3.1655306078e-7),
    (0, 4, 1, -3.4102187482e-6),
    (1, 4, 1, 1.2956717783e-6),
    (0, 5, 1, 5.0736766814e-7),
    (0, 0, 2, 9.9856169219e-6),
    (1, 0, 2, -5.8484432984e-7),
    (2, 0, 2, -4.8122251597e-6),
    (3, 0, 2, 4.9263106998e-6),
    (4, 0, 2, -1.7811974727e-6),
    (0, 1, 2, -1.1736386731e-6),
    (1, 1, 2, -5.5699154557e-6),
    (2, 1, 2, 5.4620748834e-6),
    (3, 1, 2, -1.3544185627e-6),
    (0, 2, 2, 2.1305028740e-6),
    (1, 2, 2, 3.9137387080e-7),
    (2, 2, 2, -6.5731104067e-7),
    (0, 3, 2, -4.6132540037e-7),
    (1, 3, 2, 7.7618888092e-9),
    (0, 4, 2, -6.3352916514e-8),
    (0, 0, 3, -1.1309361437e-6),
    (1, 0, 3, 3.6310188515e-7),
    (2, 0, 3, 1.6746303780e-8),
    (0, 1, 3, -3.6527006553e-7),
    (1, 1, 3, -2.7295696237e-7),
    (0, 2, 3, 2.8695905159e-7),
    (0, 0, 4, 1.0531153080e-7),
    (1, 0, 4, -1.1147125423e-7),
    (0, 1, 4, 3.1454099902e-7),
    (0, 0, 5, -1.2647261286e-8),
    (0, 0, 6, 1.9613503930e-9),
)

CRUST1_LAYER_NAMES: tuple[str, ...] = (
    "water",
    "ice",
    "upper_sediments",
    "middle_sediments",
    "lower_sediments",
    "upper_crust",
    "middle_crust",
    "lower_crust",
    "mantle",
)

SOUND_SPEED_EQUATIONS = ("mackenzie", "teos10_poly")


# --- Safe YAML serialization (YAML 1.1 signed-exponent float discipline) -----------------------------


class _SafeFloatDumper(yaml.SafeDumper):
    """YAML SafeDumper that always emits scientific notation with a decimal point and signed exponent
    (`1.0e+04`, `1.5e-05`), satisfying `tests/python/test_yaml_numbers.py`."""


def _represent_safe_float(dumper: yaml.SafeDumper, data: float):
    if math.isnan(data):
        text = ".nan"
    elif math.isinf(data):
        text = ".inf" if data > 0 else "-.inf"
    else:
        text = repr(float(data))
        if "e" in text or "E" in text:
            mantissa, exp = text.lower().split("e", 1)
            if "." not in mantissa:
                mantissa += ".0"
            sign = "+" if not exp.startswith(("+", "-")) else exp[0]
            digits = exp.lstrip("+-") or "0"
            text = f"{mantissa}e{sign}{digits}"
        elif "." not in text:
            text += ".0"
    return dumper.represent_scalar("tag:yaml.org,2002:float", text)


_SafeFloatDumper.add_representer(float, _represent_safe_float)


def to_plain_python(obj: Any) -> Any:
    """Convert NumPy scalars/arrays and tuples into plain JSON/YAML-safe Python types."""
    if isinstance(obj, np.ndarray):
        return [to_plain_python(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): to_plain_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain_python(v) for v in obj]
    if isinstance(obj, pathlib.Path):
        return str(obj)
    return obj


def dump_safe_yaml(data: dict) -> str:
    """Serialize `data` to YAML with signed exponents (`e+` / `e-`) so plain PyYAML never reads a float as `str`."""
    return yaml.dump(to_plain_python(data), Dumper=_SafeFloatDumper, sort_keys=False, allow_unicode=False)


def load_yaml_mapping(path_or_text: str | pathlib.Path) -> dict:
    """Load a YAML file via `gpusonar.config._Loader` (never raw `yaml.safe_load`)."""
    p = pathlib.Path(path_or_text)
    with open(p, "r", encoding="utf-8") as f:
        out = yaml.load(f, Loader=_Loader)  # noqa: S506 (SafeLoader subclass)
    if not isinstance(out, dict):
        raise ValueError(f"{p}: expected a YAML mapping")
    return out


# --- Clean-room seawater thermodynamics & sound speed ------------------------------------------------


def pressure_from_depth_dbar(depth_m, lat_deg: float = 30.0):
    """Sea pressure in dbar from depth `depth_m` (m, positive down) and latitude `lat_deg` (deg):
    exact positive root of Saunders (1981, *J. Phys. Oceanogr.* 11, 573-574, `confirmed`),
    `z = (1 - c1) p - c2 p^2` with `c1 = (5.92 + 5.25 sin^2(lat)) * 1e-3` and `c2 = 2.21e-6`."""
    d_arr = np.asarray(depth_m, dtype=float)
    d = np.maximum(d_arr, 0.0)
    sin2 = np.sin(np.radians(np.asarray(lat_deg, dtype=float))) ** 2
    a = 1.0 - (5.92 + 5.25 * sin2) * 1.0e-3
    c2 = 2.21e-6
    disc = np.maximum(a * a - 4.0 * c2 * d, 0.0)
    p = 2.0 * d / (a + np.sqrt(disc))
    return float(p) if d_arr.ndim == 0 and np.ndim(lat_deg) == 0 else p


def depth_from_pressure_m(pressure_dbar, lat_deg: float = 30.0):
    """Depth in metres (positive down) from sea pressure `pressure_dbar` (dbar) and `lat_deg` (deg):
    Saunders (1981, *J. Phys. Oceanogr.* 11, 573-574, `confirmed`)."""
    p_arr = np.asarray(pressure_dbar, dtype=float)
    p = np.maximum(p_arr, 0.0)
    sin2 = np.sin(np.radians(np.asarray(lat_deg, dtype=float))) ** 2
    c1 = (5.92 + 5.25 * sin2) * 1.0e-3
    z = (1.0 - c1) * p - 2.21e-6 * p * p
    return float(z) if p_arr.ndim == 0 and np.ndim(lat_deg) == 0 else z


def _unesco_potential_enthalpy_j_kg(sp_psu, pt0_c):
    """Zero-pressure specific enthalpy integral `int_0^{pt0} c_p(S_P, t', 0) dt'` [J/kg] from
    Millero, Perron and Desnoyers (1973) / UNESCO (1983, Gill 1982 App. 3 Eqs. A3.11-A3.12, `via secondary`),
    converted from IPTS-68 to ITS-90 (`t_68 = 1.00024 * t_90`)."""
    t = np.asarray(pt0_c, dtype=float) * 1.00024
    s = np.maximum(np.asarray(sp_psu, dtype=float), 0.0)
    h_w = t * (
        4217.4
        + t * (-3.720283 / 2.0 + t * (0.1412855 / 3.0 + t * (-2.654387e-3 / 4.0 + t * (2.093236e-5 / 5.0))))
    )
    h_s = s * t * (-7.6444 + t * (0.107276 / 2.0 - t * (1.3839e-3 / 3.0)))
    h_s32 = (s ** 1.5) * t * (0.17709 + t * (-4.0772e-3 / 2.0 + t * (5.3539e-5 / 3.0)))
    return (h_w + h_s + h_s32) / 1.00024


_UNESCO_CP0_NORM = float(_unesco_potential_enthalpy_j_kg(35.0, 25.0) / 25.0)


def _dv75_dct_pressure_integral(sa_g_kg, ct_c, p_dbar):
    """Exact pressure integral `int_0^P (dv_75 / dCT) dP'` [m^3 Pa / (kg K)] from Table K.1."""
    s = np.sqrt(np.maximum(sa_g_kg + 24.0, 0.0) / TEOS10_SAU_G_KG)
    tau = ct_c / TEOS10_CTU_C
    pi = p_dbar / TEOS10_PU_DBAR
    acc = np.zeros(np.broadcast(s, tau, pi).shape, dtype=float)
    for i, j, k, coef in _ROQUET_V75:
        if j > 0:
            acc = acc + coef * (j / TEOS10_CTU_C) * (s ** i) * (tau ** (j - 1)) * (pi ** (k + 1)) / (k + 1)
    return 1.0e8 * acc


def conservative_temperature_from_t(sa_g_kg, in_situ_t_c, p_dbar):
    """Conservative Temperature `CT` [deg C] from Absolute Salinity `sa_g_kg` [g/kg], in-situ
    temperature `in_situ_t_c` [deg C, ITS-90], and sea pressure `p_dbar` [dbar].

    Integrates the Maxwell adiabatic lapse relation `(dt/dP)_eta = ((273.15 + t) / c_p^0) (dv_75 / dCT)_P`
    using the Roquet et al. (2015) 75-term specific volume (`via secondary`) and converts zero-pressure
    potential temperature `pt0` via TEOS-10 Eq. (3.3.2) (`via secondary` / `ours`; agrees within
    4e-4 deg C with official GSW `gsw_CT_from_t` check vectors)."""
    sa, t, p = np.broadcast_arrays(
        np.maximum(np.asarray(sa_g_kg, dtype=float), 0.0),
        np.asarray(in_situ_t_c, dtype=float),
        np.maximum(np.asarray(p_dbar, dtype=float), 0.0),
    )
    sp = sa / TEOS10_UPS_G_KG
    pt0 = t.copy()
    ct = _unesco_potential_enthalpy_j_kg(sp, pt0) / _UNESCO_CP0_NORM
    for _ in range(3):
        dt_ad = ((273.15 + 0.5 * (t + pt0)) / TEOS10_CP0_J_KG_K) * _dv75_dct_pressure_integral(sa, ct, p)
        pt0 = t - dt_ad
        ct = _unesco_potential_enthalpy_j_kg(sp, pt0) / _UNESCO_CP0_NORM
    scalar = np.ndim(sa_g_kg) == 0 and np.ndim(in_situ_t_c) == 0 and np.ndim(p_dbar) == 0
    return float(ct) if scalar else ct


def sound_speed_teos10_poly_sa_ct(sa_g_kg, ct_c, p_dbar):
    """Seawater sound speed `c(S_A, CT, p)` [m/s] from the 75-term specific volume polynomial of
    Roquet et al. (2015, *Ocean Modelling* 90, 29-43; `via secondary`, coefficients from the GSW
    documentation's Table K.1, held to GSW's check values, `ours`): `c = v_75 / sqrt(-(dv_75 / dP)_{S_A, CT})`
    with `P` in Pa."""
    sa, ct, p = np.broadcast_arrays(
        np.maximum(np.asarray(sa_g_kg, dtype=float), 0.0),
        np.asarray(ct_c, dtype=float),
        np.maximum(np.asarray(p_dbar, dtype=float), 0.0),
    )
    s = np.sqrt((sa + 24.0) / TEOS10_SAU_G_KG)
    tau = ct / TEOS10_CTU_C
    pi = p / TEOS10_PU_DBAR
    v = np.zeros_like(sa, dtype=float)
    dv_dpi = np.zeros_like(sa, dtype=float)
    for i, j, k, coef in _ROQUET_V75:
        s_i = s ** i if i else 1.0
        tau_j = tau ** j if j else 1.0
        v += coef * s_i * tau_j * (pi ** k if k else 1.0)
        if k > 0:
            dv_dpi += k * coef * s_i * tau_j * (pi ** (k - 1) if k > 1 else 1.0)
    if np.any(dv_dpi >= 0.0):
        raise ValueError("sound_speed_teos10_poly_sa_ct: non-negative compressibility outside oceanographic range")
    c = 1.0e4 * v / np.sqrt(-dv_dpi)
    scalar = np.ndim(sa_g_kg) == 0 and np.ndim(ct_c) == 0 and np.ndim(p_dbar) == 0
    return float(c) if scalar else c


def seawater_sound_speed(
    temperature_c,
    salinity_psu=35.0,
    depth_m=0.0,
    *,
    lat_deg: float = 30.0,
    equation: str = "mackenzie",
):
    """Seawater sound speed [m/s] from in-situ temperature (`deg C`), Practical Salinity (`PSU`),
    and depth (`m`, positive down):

    - `equation="mackenzie"`: `gpusonar.acoustics.sound_speed` (Mackenzie 1981 for `S >= 5 PSU`,
      continuous Marczak-Mackenzie blend below `5 PSU`).
    - `equation="teos10_poly"`: Roquet et al. (2015) 75-term polynomial (`via secondary`: GSW's Table K.1)
      with Saunders (1981) `p(z, lat)` (`confirmed`) and Reference Salinity `S_R = (35.16504/35) S_P`."""
    if equation not in SOUND_SPEED_EQUATIONS:
        raise ValueError(f"equation must be one of {SOUND_SPEED_EQUATIONS}, got {equation!r}")
    t_arr, s_arr, z_arr = np.broadcast_arrays(
        np.asarray(temperature_c, dtype=float),
        np.asarray(salinity_psu, dtype=float),
        np.asarray(depth_m, dtype=float),
    )
    scalar = np.ndim(temperature_c) == 0 and np.ndim(salinity_psu) == 0 and np.ndim(depth_m) == 0
    if equation == "mackenzie":
        flat = np.array(
            [acoustics.sound_speed(float(t), float(s), float(z)) for t, s, z in zip(t_arr.flat, s_arr.flat, z_arr.flat)],
            dtype=float,
        ).reshape(t_arr.shape)
        return float(flat) if scalar else flat
    p_dbar = pressure_from_depth_dbar(z_arr, lat_deg=lat_deg)
    sa = np.maximum(s_arr, 0.0) * TEOS10_UPS_G_KG
    ct = conservative_temperature_from_t(sa, t_arr, p_dbar)
    out = sound_speed_teos10_poly_sa_ct(sa, ct, p_dbar)
    return float(out) if scalar else np.asarray(out, dtype=float)


def sound_speed_temperature_derivative(
    temperature_c,
    salinity_psu=35.0,
    depth_m=0.0,
    *,
    lat_deg: float = 30.0,
    equation: str = "mackenzie",
):
    """Partial derivative `dc/dT` [m/(s K)] at fixed salinity and depth, used to propagate
    climatological or sensor temperature standard deviation `sigma_T` into `sigma_c = |dc/dT| sigma_T`."""
    dt_step = 1.0e-3
    c_hi = seawater_sound_speed(np.asarray(temperature_c, dtype=float) + dt_step, salinity_psu, depth_m, lat_deg=lat_deg, equation=equation)
    c_lo = seawater_sound_speed(np.asarray(temperature_c, dtype=float) - dt_step, salinity_psu, depth_m, lat_deg=lat_deg, equation=equation)
    deriv = (np.asarray(c_hi, dtype=float) - np.asarray(c_lo, dtype=float)) / (2.0 * dt_step)
    scalar = np.ndim(temperature_c) == 0 and np.ndim(salinity_psu) == 0 and np.ndim(depth_m) == 0
    return float(deriv) if scalar else deriv


def seawater_absorption_db_per_m(
    frequency_hz,
    temperature_c=10.0,
    salinity_psu=35.0,
    depth_m=0.0,
    pH=8.0,
    *,
    model: str = "francois_garrison",
):
    """Seawater acoustic absorption [dB/m] supporting scalar or profile `(T, S, z, pH)` inputs
    (e.g. `GLODAP` / `WOA` site pH in Francois & Garrison 1982 boric-acid relaxation)."""
    f_arr = np.asarray(frequency_hz, dtype=float)
    t_arr, s_arr, d_arr, ph_arr = np.broadcast_arrays(
        np.asarray(temperature_c, dtype=float),
        np.asarray(salinity_psu, dtype=float),
        np.asarray(depth_m, dtype=float),
        np.asarray(pH, dtype=float),
    )
    if t_arr.ndim == 0:
        out = acoustics.absorption(f_arr, float(t_arr), float(s_arr), float(d_arr), float(ph_arr), model=model)
        return float(out) if f_arr.ndim == 0 else np.asarray(out, dtype=float)
    out = np.empty(np.broadcast(f_arr, t_arr).shape, dtype=float)
    f_b = np.broadcast_to(f_arr, out.shape)
    t_b = np.broadcast_to(t_arr, out.shape)
    s_b = np.broadcast_to(s_arr, out.shape)
    d_b = np.broadcast_to(d_arr, out.shape)
    p_b = np.broadcast_to(ph_arr, out.shape)
    for idx in np.ndindex(out.shape):
        out[idx] = float(
            acoustics.absorption(float(f_b[idx]), float(t_b[idx]), float(s_b[idx]), float(d_b[idx]), float(p_b[idx]), model=model)
        )
    return out


# --- Geodesy & NetCDF4 / HDF5 / CSV / JSON clean-room readers ----------------------------------------


def haversine_distance_km(lat1_deg: float, lon1_deg: float, lat2_deg: float, lon2_deg: float) -> float:
    """Great-circle distance [km] on a sphere of WGS-84 mean radius `6371.0088 km`."""
    p1, p2 = math.radians(float(lat1_deg)), math.radians(float(lat2_deg))
    dp = math.radians(float(lat2_deg) - float(lat1_deg))
    dl = math.radians(((float(lon2_deg) - float(lon1_deg) + 180.0) % 360.0) - 180.0)
    a = math.sin(0.5 * dp) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(0.5 * dl) ** 2
    return 2.0 * EARTH_MEAN_RADIUS_KM * math.asin(min(1.0, math.sqrt(max(a, 0.0))))


def _wgs84_radii_m(lat_deg: float) -> tuple[float, float]:
    """Meridional `M(phi)` and prime-vertical `N(phi)` radii of curvature [m] on WGS-84."""
    s2 = math.sin(math.radians(float(lat_deg))) ** 2
    denom = math.sqrt(1.0 - WGS84_E2 * s2)
    m_rad = WGS84_A_M * (1.0 - WGS84_E2) / (denom ** 3)
    n_rad = WGS84_A_M / denom
    return m_rad, n_rad


def _is_url(source: Any) -> bool:
    return isinstance(source, str) and source.startswith(("http://", "https://"))


def _resolve_local_path(source: str | pathlib.Path, *, allow_network: bool = False, timeout_s: float = 30.0) -> tuple[pathlib.Path, bool]:
    """Return `(local_path, is_temporary)`; refuses network URLs unless `allow_network=True`."""
    if _is_url(source):
        if not allow_network:
            raise PermissionError(
                f"network fetch for {source!r} is disabled by default; pass allow_network=True (--live) explicitly"
            )
        suffix = pathlib.Path(urllib.parse.urlparse(str(source)).path).suffix or ".nc"
        fd, tmp_name = tempfile.mkstemp(prefix="gpusonar_env_", suffix=suffix)
        os.close(fd)
        tmp_path = pathlib.Path(tmp_name)
        try:
            with urllib.request.urlopen(str(source), timeout=float(timeout_s)) as resp, open(tmp_path, "wb") as dst:  # noqa: S310
                dst.write(resp.read())
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return tmp_path, True
    p = pathlib.Path(source)
    if not p.exists():
        raise FileNotFoundError(f"environment feed file not found: {p}")
    return p, False


def _read_cf_var(group, names: tuple[str, ...]) -> np.ndarray | None:
    """Read the first matching dataset in an `h5py` NetCDF4/HDF5 group, applying CF `_FillValue`,
    `missing_value`, `scale_factor`, and `add_offset` attributes into float64 with `NaN` for missing."""
    lookup = {k.lower(): k for k in group.keys()}
    ds_name = None
    for cand in names:
        if cand in group:
            ds_name = cand
            break
        if cand.lower() in lookup:
            ds_name = lookup[cand.lower()]
            break
    if ds_name is None:
        return None
    ds = group[ds_name]
    raw = np.asarray(ds[...])
    if raw.dtype.kind in ("S", "U", "O"):
        return raw
    arr = raw.astype(float)
    for attr_key in ("_FillValue", "missing_value"):
        if attr_key in ds.attrs:
            fv = np.asarray(ds.attrs[attr_key], dtype=float).reshape(-1)
            for v in fv:
                if np.isfinite(v):
                    arr[np.isclose(raw.astype(float), v, rtol=0.0, atol=1e-6)] = np.nan
    scale = float(np.asarray(ds.attrs.get("scale_factor", 1.0)).reshape(-1)[0])
    offset = float(np.asarray(ds.attrs.get("add_offset", 0.0)).reshape(-1)[0])
    arr = arr * scale + offset
    arr[np.abs(arr) > 1.0e19] = np.nan
    return arr


def _align_lon_to_grid(lon_deg: float, grid_lon: np.ndarray) -> float:
    """Wrap `lon_deg` into the convention of `grid_lon` (`[0, 360)` vs `[-180, 180)`)."""
    lo, hi = float(np.nanmin(grid_lon)), float(np.nanmax(grid_lon))
    val = float(lon_deg)
    if hi > 180.0 and val < 0.0:
        val = val % 360.0
    elif lo < 0.0 and val > 180.0:
        val = ((val + 180.0) % 360.0) - 180.0
    return val


def _bilinear_profile_at(field_3d: np.ndarray, lat_axis: np.ndarray, lon_axis: np.ndarray, lat: float, lon: float) -> np.ndarray:
    """Bilinearly interpolate `[n_depth, n_lat, n_lon]` at `(lat, lon)`, renormalising weights around
    `NaN` coastal cells so valid wet corners contribute without bias."""
    lat_arr = np.asarray(lat_axis, dtype=float)
    lon_arr = np.asarray(lon_axis, dtype=float)
    arr = np.asarray(field_3d, dtype=float)
    if lat_arr[0] > lat_arr[-1]:
        lat_arr = lat_arr[::-1]
        arr = arr[:, ::-1, :]
    if lon_arr[0] > lon_arr[-1]:
        lon_arr = lon_arr[::-1]
        arr = arr[:, :, ::-1]
    q_lat = float(np.clip(lat, lat_arr[0], lat_arr[-1]))
    q_lon = float(np.clip(_align_lon_to_grid(lon, lon_arr), lon_arr[0], lon_arr[-1]))

    if len(lat_arr) == 1:
        i0 = i1 = 0
        wy = 0.0
    else:
        i1 = int(np.clip(np.searchsorted(lat_arr, q_lat, side="right"), 1, len(lat_arr) - 1))
        i0 = i1 - 1
        wy = (q_lat - lat_arr[i0]) / max(lat_arr[i1] - lat_arr[i0], 1.0e-12)
    if len(lon_arr) == 1:
        j0 = j1 = 0
        wx = 0.0
    else:
        j1 = int(np.clip(np.searchsorted(lon_arr, q_lon, side="right"), 1, len(lon_arr) - 1))
        j0 = j1 - 1
        wx = (q_lon - lon_arr[j0]) / max(lon_arr[j1] - lon_arr[j0], 1.0e-12)

    corners = np.stack([arr[:, i0, j0], arr[:, i0, j1], arr[:, i1, j0], arr[:, i1, j1]], axis=-1)
    weights = np.array([(1.0 - wy) * (1.0 - wx), (1.0 - wy) * wx, wy * (1.0 - wx), wy * wx], dtype=float)
    valid = np.isfinite(corners)
    w_mat = np.where(valid, weights[None, :], 0.0)
    w_sum = w_mat.sum(axis=-1)
    num = np.where(valid, corners * w_mat, 0.0).sum(axis=-1)
    return np.where(w_sum > 0.0, num / np.where(w_sum > 0.0, w_sum, 1.0), np.nan)


def _select_month_slice(arr: np.ndarray | None, month: int | None) -> np.ndarray | None:
    """Reduce an optional leading `time` / `month` dimension `[n_time, n_depth, n_lat, n_lon]` to 3-D."""
    if arr is None:
        return None
    if arr.ndim == 4:
        if month is None:
            idx = 0
        else:
            m = int(month)
            if not 1 <= m <= 12:
                raise ValueError(f"month must be 1..12, got {month!r}")
            idx = min(m - 1, arr.shape[0] - 1)
        return arr[idx]
    if arr.ndim in (1, 3):
        return arr
    raise ValueError(f"expected 1-D, 3-D or 4-D climatology array, got shape {arr.shape}")


def _parse_epoch_s(value: Any) -> float | None:
    """Parse epoch seconds, ISO-8601 timestamp string, or numeric float."""
    if value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, str) and value.strip():
        s = value.strip()
        try:
            return float(s)
        except ValueError:
            iso = s[:-1] + "+00:00" if s.endswith("Z") else s
            parsed = dt.datetime.fromisoformat(iso)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=dt.timezone.utc)
            return parsed.timestamp()
    return None


def _strictly_increasing_dedup(depths: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """Sort by `depths`, average duplicate depth knots, and require >= 2 finite knots."""
    d = np.asarray(depths, dtype=float).reshape(-1)
    cols = [np.asarray(a, dtype=float).reshape(-1) for a in arrays]
    mask = np.isfinite(d) & (d >= 0.0)
    for col in cols:
        mask &= np.isfinite(col)
    d = d[mask]
    cols = [c[mask] for c in cols]
    if d.size < 2:
        raise ValueError("sound-speed profile requires at least two valid depth levels")
    order = np.argsort(d, kind="mergesort")
    d = d[order]
    cols = [c[order] for c in cols]
    uniq_d, inv, counts = np.unique(np.round(d, 6), return_inverse=True, return_counts=True)
    if uniq_d.size == d.size:
        return (d, *cols)
    merged = [np.bincount(inv, weights=c) / counts for c in cols]
    if uniq_d.size < 2:
        raise ValueError("sound-speed profile requires at least two distinct depth levels")
    return (uniq_d, *merged)


# --- 1. World Ocean Atlas 2023 (WOA23) + GLODAP pH profile loader -----------------------------------


def _read_woa_table_source(source: dict | pathlib.Path) -> dict:
    """Read a tabular CSV/JSON/YAML/dict climatology profile."""
    if isinstance(source, dict):
        data = dict(source)
    else:
        suf = source.suffix.lower()
        if suf == ".json":
            data = json.loads(source.read_text(encoding="utf-8"))
        elif suf in (".yaml", ".yml"):
            data = load_yaml_mapping(source)
        elif suf == ".csv":
            with open(source, "r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            data = {
                "depths_m": [float(r.get("depth_m") or r.get("depth") or r["z"]) for r in rows],
                "temperature_c": [float(r.get("temperature_c") or r.get("t_an") or r["temp"]) for r in rows],
                "salinity_psu": [float(r.get("salinity_psu") or r.get("s_an") or r.get("sal", 35.0)) for r in rows],
            }
            if rows and any(k in rows[0] for k in ("t_sd", "temp_sd", "sigma_t")):
                data["t_sd"] = [float(r.get("t_sd") or r.get("temp_sd") or r["sigma_t"]) for r in rows]
            if rows and any(k in rows[0] for k in ("pH", "ph")):
                data["pH_profile"] = [float(r.get("pH") or r["ph"]) for r in rows]
        else:
            raise ValueError(f"unsupported WOA23 source format: {source}")
    return data


def load_woa23_profile(
    source: Any,
    lat: float,
    lon: float,
    month: int | None = None,
    pH: float = 8.0,
    *,
    equation: str = "mackenzie",
    default_salinity_psu: float = 35.0,
    allow_network: bool = False,
    timeout_s: float = 30.0,
) -> dict:
    """Load a World Ocean Atlas 2023 (`WOA23`) climatological `(T(z), S(z))` profile at `(lat, lon)`,
    convert to sound speed `c(z)` (`mackenzie` or `teos10_poly`), and propagate temperature standard
    deviation `t_sd` into depth-dependent `sigma_m_s = |dc/dT| t_sd`.

    `source` may be a NetCDF4/HDF5 file (`lat`, `lon`, `depth`, `t_an`, `s_an`, optional `t_sd` and
    `ph`/`phtsinsitutp`), a `(temp_nc, sal_nc)` tuple or `{"temperature": ..., "salinity": ..., "ph": ...}`
    mapping of separate WOA23/GLODAP NetCDF4 files, a CSV/JSON/YAML file, or an in-memory `dict`."""
    if equation not in SOUND_SPEED_EQUATIONS:
        raise ValueError(f"equation must be one of {SOUND_SPEED_EQUATIONS}, got {equation!r}")

    temps = sals = t_sd = ph_prof = depths = None
    source_desc: Any = str(source) if not isinstance(source, dict) else "in-memory dict"

    if isinstance(source, tuple) or (isinstance(source, dict) and "temperature" in source and "depths_m" not in source and "depth_m" not in source):
        import h5py

        if isinstance(source, tuple):
            t_src, s_src = source[0], source[1]
            ph_src = source[2] if len(source) > 2 else None
        else:
            t_src, s_src, ph_src = source["temperature"], source.get("salinity"), source.get("ph")
        source_desc = {"temperature": str(t_src), "salinity": str(s_src) if s_src else None, "ph": str(ph_src) if ph_src else None}
        t_path, t_tmp = _resolve_local_path(t_src, allow_network=allow_network, timeout_s=timeout_s)
        try:
            with h5py.File(t_path, "r") as hf:
                lat_ax = _read_cf_var(hf, ("lat", "latitude"))
                lon_ax = _read_cf_var(hf, ("lon", "longitude"))
                depths = _read_cf_var(hf, ("depth", "z", "lev"))
                t_grid = _select_month_slice(_read_cf_var(hf, ("t_an", "t_mn", "temperature", "temp")), month)
                tsd_grid = _select_month_slice(_read_cf_var(hf, ("t_sd", "t_se", "temp_std", "sigma_t")), month)
                if lat_ax is None or lon_ax is None or depths is None or t_grid is None:
                    raise ValueError(f"{t_path}: missing CF lat/lon/depth/t_an variables")
                temps = _bilinear_profile_at(t_grid, lat_ax, lon_ax, lat, lon)
                if tsd_grid is not None:
                    t_sd = _bilinear_profile_at(tsd_grid, lat_ax, lon_ax, lat, lon)
        finally:
            if t_tmp:
                t_path.unlink(missing_ok=True)
        if s_src is not None:
            s_path, s_tmp = _resolve_local_path(s_src, allow_network=allow_network, timeout_s=timeout_s)
            try:
                with h5py.File(s_path, "r") as hf:
                    lat_ax = _read_cf_var(hf, ("lat", "latitude"))
                    lon_ax = _read_cf_var(hf, ("lon", "longitude"))
                    s_depths = _read_cf_var(hf, ("depth", "z", "lev"))
                    s_grid = _select_month_slice(_read_cf_var(hf, ("s_an", "s_mn", "salinity", "sal", "psal")), month)
                    if lat_ax is None or lon_ax is None or s_depths is None or s_grid is None:
                        raise ValueError(f"{s_path}: missing CF lat/lon/depth/s_an variables")
                    s_col = _bilinear_profile_at(s_grid, lat_ax, lon_ax, lat, lon)
                    sals = np.interp(depths, s_depths, s_col) if not np.array_equal(s_depths, depths) else s_col
            finally:
                if s_tmp:
                    s_path.unlink(missing_ok=True)
        if ph_src is not None:
            p_path, p_tmp = _resolve_local_path(ph_src, allow_network=allow_network, timeout_s=timeout_s)
            try:
                with h5py.File(p_path, "r") as hf:
                    lat_ax = _read_cf_var(hf, ("lat", "latitude"))
                    lon_ax = _read_cf_var(hf, ("lon", "longitude"))
                    p_depths = _read_cf_var(hf, ("depth", "z", "lev"))
                    p_grid = _select_month_slice(_read_cf_var(hf, ("phtsinsitutp", "ph", "pH", "ph_an")), month)
                    if lat_ax is not None and lon_ax is not None and p_depths is not None and p_grid is not None:
                        p_col = _bilinear_profile_at(p_grid, lat_ax, lon_ax, lat, lon)
                        ph_prof = np.interp(depths, p_depths, p_col) if not np.array_equal(p_depths, depths) else p_col
            finally:
                if p_tmp:
                    p_path.unlink(missing_ok=True)
    elif isinstance(source, dict) or (
        isinstance(source, (str, pathlib.Path))
        and not _is_url(source)
        and pathlib.Path(source).suffix.lower() in (".csv", ".json", ".yaml", ".yml")
    ):
        tbl = _read_woa_table_source(source if isinstance(source, dict) else pathlib.Path(source))
        depths = np.asarray(tbl.get("depths_m") if "depths_m" in tbl else tbl["depth_m"], dtype=float)
        temps = np.asarray(tbl.get("temperature_c") if "temperature_c" in tbl else tbl["t_an"], dtype=float)
        if "salinity_psu" in tbl or "s_an" in tbl:
            sals = np.asarray(tbl.get("salinity_psu") if "salinity_psu" in tbl else tbl["s_an"], dtype=float)
        if "t_sd" in tbl:
            t_sd = np.asarray(tbl["t_sd"], dtype=float)
        if "pH_profile" in tbl:
            ph_prof = np.asarray(tbl["pH_profile"], dtype=float)
        elif "pH" in tbl and isinstance(tbl["pH"], (int, float)):
            pH = float(tbl["pH"])
    else:
        import h5py

        nc_path, is_tmp = _resolve_local_path(source, allow_network=allow_network, timeout_s=timeout_s)
        try:
            with h5py.File(nc_path, "r") as hf:
                lat_ax = _read_cf_var(hf, ("lat", "latitude"))
                lon_ax = _read_cf_var(hf, ("lon", "longitude"))
                depths = _read_cf_var(hf, ("depth", "z", "lev"))
                t_raw = _select_month_slice(_read_cf_var(hf, ("t_an", "t_mn", "temperature", "temp")), month)
                s_raw = _select_month_slice(_read_cf_var(hf, ("s_an", "s_mn", "salinity", "sal", "psal")), month)
                tsd_raw = _select_month_slice(_read_cf_var(hf, ("t_sd", "t_se", "temp_std", "sigma_t")), month)
                ph_raw = _select_month_slice(_read_cf_var(hf, ("phtsinsitutp", "ph", "pH", "ph_an")), month)
                if depths is None or t_raw is None:
                    raise ValueError(f"{nc_path}: missing required WOA23 `depth` and `t_an`/`temperature` datasets")
                if t_raw.ndim == 3:
                    if lat_ax is None or lon_ax is None:
                        raise ValueError(f"{nc_path}: 3-D WOA23 field requires `lat` and `lon` coordinate datasets")
                    temps = _bilinear_profile_at(t_raw, lat_ax, lon_ax, lat, lon)
                    sals = _bilinear_profile_at(s_raw, lat_ax, lon_ax, lat, lon) if s_raw is not None and s_raw.ndim == 3 else s_raw
                    t_sd = _bilinear_profile_at(tsd_raw, lat_ax, lon_ax, lat, lon) if tsd_raw is not None and tsd_raw.ndim == 3 else tsd_raw
                    ph_prof = _bilinear_profile_at(ph_raw, lat_ax, lon_ax, lat, lon) if ph_raw is not None and ph_raw.ndim == 3 else ph_raw
                else:
                    temps, sals, t_sd, ph_prof = t_raw, s_raw, tsd_raw, ph_raw
        finally:
            if is_tmp:
                nc_path.unlink(missing_ok=True)

    if sals is None:
        sals = np.full_like(temps, float(default_salinity_psu), dtype=float)
    else:
        sals = np.where(np.isfinite(sals), sals, float(default_salinity_psu))

    extra_cols = []
    has_tsd = t_sd is not None and np.any(np.isfinite(t_sd))
    has_ph_prof = ph_prof is not None and np.any(np.isfinite(ph_prof))
    if has_tsd:
        extra_cols.append(np.where(np.isfinite(t_sd), np.maximum(t_sd, 0.0), 0.0))
    if has_ph_prof:
        extra_cols.append(np.where(np.isfinite(ph_prof), ph_prof, float(pH)))

    deduped = _strictly_increasing_dedup(depths, temps, sals, *extra_cols)
    z_out, t_out, s_out = deduped[0], deduped[1], deduped[2]
    col_idx = 3
    tsd_out = deduped[col_idx] if has_tsd else None
    if has_tsd:
        col_idx += 1
    ph_vec = deduped[col_idx] if has_ph_prof else None

    c_out = np.asarray(seawater_sound_speed(t_out, s_out, z_out, lat_deg=float(lat), equation=equation), dtype=float)
    if tsd_out is not None:
        dc_dt = np.abs(sound_speed_temperature_derivative(t_out, s_out, z_out, lat_deg=float(lat), equation=equation))
        sigma_c = np.maximum(dc_dt * tsd_out, 1.0e-3)
        sigma_list: list[float] | None = [float(v) for v in sigma_c]
    else:
        sigma_list = None

    ph_scalar = float(np.nanmean(ph_vec)) if ph_vec is not None else float(pH)
    eq_prov = (
        "Mackenzie (1981), J. Acoust. Soc. Am. 70, 807-812 (gpusonar.acoustics.sound_speed)"
        if equation == "mackenzie"
        else "Roquet et al. (2015), Ocean Modelling 90, 29-43, 75-term polynomial (via secondary: coefficients from the GSW "
              "documentation's Table K.1; the paper not opened; D-315)"
    )
    out = {
        "depths_m": [float(v) for v in z_out],
        "speeds_m_s": [float(v) for v in c_out],
        "depth_m": [float(v) for v in z_out],
        "speed_m_s": [float(v) for v in c_out],
        "sigma_m_s": sigma_list,
        "temperature_c": [float(v) for v in t_out],
        "salinity_psu": [float(v) for v in s_out],
        "pH": ph_scalar,
        "lat": float(lat),
        "lon": float(lon),
        "month": int(month) if month is not None else None,
        "equation": equation,
        "provenance": {
            "rung": "woa23",
            "source": source_desc,
            "climatology": ("World Ocean Atlas 2023 (NOAA NCEI): public domain, a US-government work, by the OWNER'S RULING of "
                            "2026-12-08; NCEI states the data are 'openly available to the public' and asks for acknowledgment "
                            "(docs/OPEN_SOURCE.md, sonar-pavk)"),
            "sound_speed_equation": eq_prov,
            "sigma_derivation": "|dc/dT| * t_sd (first-order error propagation, ours)" if sigma_list is not None else "none (no t_sd in source)",
            "pH_source": "gridded pH field in source (GLODAP/WOA)" if ph_vec is not None else "caller scalar pH",
            "status": "confirmed",
        },
    }
    if ph_vec is not None:
        out["pH_profile"] = [float(v) for v in ph_vec]
    return out


# --- 2. Argo GDAC / CMEMS / vehicle CTD cast loader --------------------------------------------------


def load_ctd_cast(
    source: Any,
    *,
    ref_lat: float | None = None,
    ref_lon: float | None = None,
    ref_epoch_s: float | None = None,
    max_days: float = 7.0,
    max_distance_km: float = 100.0,
    equation: str = "mackenzie",
    pH: float = 8.0,
    default_sigma_m_s: float = 0.05,
    allow_network: bool = False,
    timeout_s: float = 30.0,
) -> dict:
    """Load an `Argo` GDAC, `CMEMS`, or vehicle CTD cast (HDF5/NetCDF4 `PRES`/`DEPTH`, `TEMP`, `PSAL`
    or CSV/JSON/YAML/dict), evaluate Haversine offset `distance_km` and `age_days`, flag `stale` and
    `too_far`, and convert `(T(z), S(z))` to `c(z)`."""
    if equation not in SOUND_SPEED_EQUATIONS:
        raise ValueError(f"equation must be one of {SOUND_SPEED_EQUATIONS}, got {equation!r}")

    cast_lat: float | None = None
    cast_lon: float | None = None
    cast_epoch_s: float | None = None
    direct_age_days: float | None = None
    depths = pres = temps = sals = direct_c = temp_sd = None
    source_desc: Any = str(source) if not isinstance(source, dict) else "in-memory dict"

    if isinstance(source, dict) or (
        isinstance(source, (str, pathlib.Path))
        and not _is_url(source)
        and pathlib.Path(source).suffix.lower() in (".csv", ".json", ".yaml", ".yml")
    ):
        if isinstance(source, dict):
            data = dict(source)
        else:
            p = pathlib.Path(source)
            suf = p.suffix.lower()
            if suf == ".json":
                data = json.loads(p.read_text(encoding="utf-8"))
            elif suf in (".yaml", ".yml"):
                data = load_yaml_mapping(p)
            else:
                with open(p, "r", encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                if not rows:
                    raise ValueError(f"{p}: empty CTD CSV")
                data = {}
                if any(k in rows[0] for k in ("depth_m", "depth", "DEPTH")):
                    data["depths_m"] = [float(r.get("depth_m") or r.get("depth") or r["DEPTH"]) for r in rows]
                if any(k in rows[0] for k in ("pres_dbar", "PRES", "pressure_dbar")):
                    data["pres_dbar"] = [float(r.get("pres_dbar") or r.get("PRES") or r["pressure_dbar"]) for r in rows]
                if any(k in rows[0] for k in ("temperature_c", "TEMP", "temp")):
                    data["temperature_c"] = [float(r.get("temperature_c") or r.get("TEMP") or r["temp"]) for r in rows]
                if any(k in rows[0] for k in ("salinity_psu", "PSAL", "salinity")):
                    data["salinity_psu"] = [float(r.get("salinity_psu") or r.get("PSAL") or r["salinity"]) for r in rows]
                if any(k in rows[0] for k in ("speed_m_s", "c_m_s", "sound_speed_m_s")):
                    data["speeds_m_s"] = [float(r.get("speed_m_s") or r.get("c_m_s") or r["sound_speed_m_s"]) for r in rows]
                for mk, tk in (("lat", "lat"), ("latitude", "lat"), ("lon", "lon"), ("longitude", "lon"), ("epoch_s", "epoch_s"), ("time", "epoch_s")):
                    if mk in rows[0] and rows[0][mk] != "":
                        data.setdefault(tk, rows[0][mk])
        if data.get("lat") is not None or data.get("latitude") is not None:
            cast_lat = float(data["lat"] if data.get("lat") is not None else data["latitude"])
        if data.get("lon") is not None or data.get("longitude") is not None:
            cast_lon = float(data["lon"] if data.get("lon") is not None else data["longitude"])
        cast_epoch_s = _parse_epoch_s(data.get("epoch_s", data.get("timestamp", data.get("time"))))
        if data.get("age_days") is not None:
            direct_age_days = float(data["age_days"])
        if "depths_m" in data or "depth_m" in data:
            depths = np.asarray(data["depths_m"] if "depths_m" in data else data["depth_m"], dtype=float)
        if "pres_dbar" in data or "PRES" in data:
            pres = np.asarray(data["pres_dbar"] if "pres_dbar" in data else data["PRES"], dtype=float)
        if "temperature_c" in data or "TEMP" in data:
            temps = np.asarray(data["temperature_c"] if "temperature_c" in data else data["TEMP"], dtype=float)
        if "salinity_psu" in data or "PSAL" in data:
            sals = np.asarray(data["salinity_psu"] if "salinity_psu" in data else data["PSAL"], dtype=float)
        if "speeds_m_s" in data or "speed_m_s" in data:
            direct_c = np.asarray(data["speeds_m_s"] if "speeds_m_s" in data else data["speed_m_s"], dtype=float)
        if "sigma_m_s" in data and data["sigma_m_s"] is not None:
            temp_sd = np.asarray(data["sigma_m_s"], dtype=float)
    else:
        import h5py

        nc_path, is_tmp = _resolve_local_path(source, allow_network=allow_network, timeout_s=timeout_s)
        try:
            with h5py.File(nc_path, "r") as hf:
                lat_arr = _read_cf_var(hf, ("LATITUDE", "lat", "latitude"))
                lon_arr = _read_cf_var(hf, ("LONGITUDE", "lon", "longitude"))
                juld_arr = _read_cf_var(hf, ("JULD", "juld"))
                epoch_arr = _read_cf_var(hf, ("epoch_s", "TIME", "time"))
                p_arr = _read_cf_var(hf, ("PRES_ADJUSTED", "PRES", "pres", "pressure"))
                z_arr = _read_cf_var(hf, ("DEPTH", "DEPH", "depth", "z"))
                t_arr = _read_cf_var(hf, ("TEMP_ADJUSTED", "TEMP", "temp", "temperature"))
                s_arr = _read_cf_var(hf, ("PSAL_ADJUSTED", "PSAL", "psal", "salinity"))
                c_arr = _read_cf_var(hf, ("SOUND_SPEED", "sound_speed", "c_m_s"))

                prof_idx = 0
                if lat_arr is not None and lon_arr is not None and lat_arr.size > 1 and ref_lat is not None and ref_lon is not None:
                    dists = [
                        haversine_distance_km(ref_lat, ref_lon, float(la), float(lo))
                        if np.isfinite(la) and np.isfinite(lo)
                        else float("inf")
                        for la, lo in zip(lat_arr.reshape(-1), lon_arr.reshape(-1))
                    ]
                    prof_idx = int(np.argmin(dists))

                def _pick_prof(arr: np.ndarray | None) -> np.ndarray | None:
                    if arr is None:
                        return None
                    if arr.ndim == 2:
                        return arr[min(prof_idx, arr.shape[0] - 1)]
                    return arr.reshape(-1)

                if lat_arr is not None and lat_arr.size > 0:
                    val = float(lat_arr.reshape(-1)[min(prof_idx, lat_arr.size - 1)])
                    cast_lat = val if math.isfinite(val) else None
                if lon_arr is not None and lon_arr.size > 0:
                    val = float(lon_arr.reshape(-1)[min(prof_idx, lon_arr.size - 1)])
                    cast_lon = val if math.isfinite(val) else None
                if juld_arr is not None and juld_arr.size > 0:
                    jd = float(juld_arr.reshape(-1)[min(prof_idx, juld_arr.size - 1)])
                    if math.isfinite(jd):
                        cast_epoch_s = (ARGO_EPOCH_UTC + dt.timedelta(days=jd)).timestamp()
                elif epoch_arr is not None and epoch_arr.size > 0:
                    ep = float(epoch_arr.reshape(-1)[min(prof_idx, epoch_arr.size - 1)])
                    if math.isfinite(ep):
                        cast_epoch_s = ep
                elif "epoch_s" in hf.attrs:
                    cast_epoch_s = _parse_epoch_s(hf.attrs["epoch_s"])

                pres = _pick_prof(p_arr)
                depths = _pick_prof(z_arr)
                temps = _pick_prof(t_arr)
                sals = _pick_prof(s_arr)
                direct_c = _pick_prof(c_arr)
        finally:
            if is_tmp:
                nc_path.unlink(missing_ok=True)

    lat_for_p = cast_lat if cast_lat is not None else (float(ref_lat) if ref_lat is not None else 30.0)
    if depths is None:
        if pres is None:
            raise ValueError("CTD cast requires `DEPTH` / `depths_m` or `PRES` / `pres_dbar`")
        depths = np.asarray(depth_from_pressure_m(pres, lat_deg=lat_for_p), dtype=float)

    if direct_c is not None and temps is None:
        s_fill = sals if sals is not None else np.full_like(depths, 35.0, dtype=float)
        z_out, c_out, s_out = _strictly_increasing_dedup(depths, direct_c, s_fill)
        t_list = None
        s_list = [float(v) for v in s_out]
    else:
        if temps is None:
            raise ValueError("CTD cast requires `TEMP` / `temperature_c` (or direct `speeds_m_s`)")
        s_fill = np.where(np.isfinite(sals), sals, 35.0) if sals is not None else np.full_like(temps, 35.0, dtype=float)
        if temp_sd is not None and temp_sd.shape == depths.shape:
            z_out, t_out, s_out, sig_out = _strictly_increasing_dedup(depths, temps, s_fill, temp_sd)
        else:
            z_out, t_out, s_out = _strictly_increasing_dedup(depths, temps, s_fill)
            sig_out = None
        c_out = np.asarray(seawater_sound_speed(t_out, s_out, z_out, lat_deg=lat_for_p, equation=equation), dtype=float)
        t_list = [float(v) for v in t_out]
        s_list = [float(v) for v in s_out]
        temp_sd = sig_out

    sigma_vec = (
        [float(v) for v in np.maximum(temp_sd, 1.0e-3)]
        if temp_sd is not None and temp_sd.shape == z_out.shape
        else [float(default_sigma_m_s)] * int(z_out.size)
    )

    distance_km: float | None = None
    if ref_lat is not None and ref_lon is not None and cast_lat is not None and cast_lon is not None:
        distance_km = haversine_distance_km(ref_lat, ref_lon, cast_lat, cast_lon)
    age_days: float | None = direct_age_days
    if age_days is None and ref_epoch_s is not None and cast_epoch_s is not None:
        age_days = abs(float(ref_epoch_s) - float(cast_epoch_s)) / 86400.0

    stale = bool(age_days is not None and age_days > float(max_days))
    too_far = bool(distance_km is not None and distance_km > float(max_distance_km))
    reasons: list[str] = []
    if stale:
        reasons.append(f"stale: age {age_days:.2f} d exceeds max_days {float(max_days):.2f} d")
    if too_far:
        reasons.append(f"too_far: distance {distance_km:.2f} km exceeds max_distance_km {float(max_distance_km):.2f} km")

    return {
        "depths_m": [float(v) for v in z_out],
        "speeds_m_s": [float(v) for v in c_out],
        "depth_m": [float(v) for v in z_out],
        "speed_m_s": [float(v) for v in c_out],
        "sigma_m_s": sigma_vec,
        "temperature_c": t_list,
        "salinity_psu": s_list,
        "pH": float(pH),
        "lat": cast_lat,
        "lon": cast_lon,
        "epoch_s": cast_epoch_s,
        "distance_km": distance_km,
        "age_days": age_days,
        "stale": stale,
        "too_far": too_far,
        "accepted": not (stale or too_far),
        "rejection_reasons": reasons,
        "equation": equation,
        "provenance": {
            "rung": "cast",
            "source": source_desc,
            "distance_km": distance_km,
            "age_days": age_days,
            "stale": stale,
            "too_far": too_far,
            "accepted": not (stale or too_far),
            "rejection_reasons": reasons,
            "sound_speed_equation": equation,
            "depth_from_pressure": "Saunders (1981) quadratic" if pres is not None else "direct depth",
            "status": "confirmed",
        },
    }


# --- 3. Ordered SSP fallback ladder (`cast -> forecast -> woa23`) + local anchoring -------------------


def _anchor_profile_at_depth(
    profile: dict,
    *,
    local_c_m_s: float,
    anchor_depth_m: float,
    decay_m: float = 75.0,
    local_sigma_m_s: float = 0.05,
) -> tuple[dict, float]:
    """Smoothly shift `profile` by `(local_c_m_s - c(anchor_depth_m)) * exp(-|z - anchor_depth_m| / decay_m)`."""
    z = np.asarray(profile["depths_m"], dtype=float)
    c = np.asarray(profile["speeds_m_s"], dtype=float)
    z0 = float(anchor_depth_m)
    if z0 < z[0] or z0 > z[-1]:
        raise ValueError(f"anchor_depth_m {z0:g} m lies outside profile depth span [{z[0]:g}, {z[-1]:g}] m")
    if not np.any(np.isclose(z, z0, atol=1e-6)):
        c_at_z0 = float(np.interp(z0, z, c))
        ins = int(np.searchsorted(z, z0))
        z_new = np.insert(z, ins, z0)
        c_new = np.insert(c, ins, c_at_z0)
        sig_old = profile.get("sigma_m_s")
        if sig_old is not None:
            s_arr = np.asarray(sig_old, dtype=float)
            s_new = np.insert(s_arr, ins, float(np.interp(z0, z, s_arr)))
        else:
            s_new = None
        z, c = z_new, c_new
    else:
        s_new = np.asarray(profile["sigma_m_s"], dtype=float) if profile.get("sigma_m_s") is not None else None

    offset = float(local_c_m_s) - float(np.interp(z0, z, c))
    w = np.ones_like(z) if float(decay_m) <= 0.0 else np.exp(-np.abs(z - z0) / float(decay_m))
    c_anchored = c + offset * w
    if s_new is not None:
        sig_anchored = [float(v) for v in (w * float(local_sigma_m_s) + (1.0 - w) * s_new)]
    else:
        sig_anchored = None

    out = dict(profile)
    out["depths_m"] = [float(v) for v in z]
    out["speeds_m_s"] = [float(v) for v in c_anchored]
    out["depth_m"] = out["depths_m"]
    out["speed_m_s"] = out["speeds_m_s"]
    out["sigma_m_s"] = sig_anchored
    prov = dict(profile.get("provenance") or {})
    prov.update(
        anchored_local=True,
        anchor_depth_m=z0,
        anchor_local_c_m_s=float(local_c_m_s),
        anchor_offset_m_s=offset,
        anchor_decay_m=float(decay_m),
    )
    out["provenance"] = prov
    return out, offset


def resolve_ssp_ladder(
    lat: float,
    lon: float,
    *,
    cast: Any = None,
    forecast: Any = None,
    woa: Any = None,
    ref_epoch_s: float | None = None,
    month: int | None = None,
    pH: float = 8.0,
    equation: str = "mackenzie",
    max_days: float = 7.0,
    max_distance_km: float = 100.0,
    anchor_local_c: float | None = None,
    anchor_depth_m: float | None = None,
    anchor_decay_m: float = 75.0,
    anchor_sigma_m_s: float = 0.05,
    allow_network: bool = False,
) -> dict:
    """Resolve a sound-speed profile via the ordered clean-room ladder `cast -> forecast -> woa23`.

    Each candidate rung is checked against `max_days` and `max_distance_km` when spatiotemporal
    metadata are present; stale or distant rungs are rejected with explicit reasons in `skipped`.
    When `anchor_local_c` and `anchor_depth_m` are provided, applies exponential local-CTD anchoring."""
    skipped: list[dict] = []
    selected_rung: str | None = None
    selected_profile: dict | None = None

    def _eval_cast_like(rung_name: str, src: Any) -> dict | None:
        if src is None:
            skipped.append({"rung": rung_name, "reasons": ["not_supplied"]})
            return None
        try:
            loaded = load_ctd_cast(
                src,
                ref_lat=lat,
                ref_lon=lon,
                ref_epoch_s=ref_epoch_s,
                max_days=max_days,
                max_distance_km=max_distance_km,
                equation=equation,
                pH=pH,
                allow_network=allow_network,
            )
        except Exception as exc:
            skipped.append({"rung": rung_name, "reasons": [f"load_error: {exc}"]})
            return None
        loaded["provenance"]["rung"] = rung_name
        if not loaded["accepted"]:
            skipped.append({"rung": rung_name, "reasons": list(loaded["rejection_reasons"])})
            return None
        return loaded

    if cast is not None or forecast is not None or woa is not None:
        cand = _eval_cast_like("cast", cast)
        if cand is not None:
            selected_rung, selected_profile = "cast", cand
        else:
            cand = _eval_cast_like("forecast", forecast)
            if cand is not None:
                selected_rung, selected_profile = "forecast", cand
            elif woa is not None:
                selected_profile = load_woa23_profile(
                    woa, lat, lon, month=month, pH=pH, equation=equation, allow_network=allow_network
                )
                selected_rung = "woa23"
            else:
                skipped.append({"rung": "woa23", "reasons": ["not_supplied"]})

    if selected_profile is None or selected_rung is None:
        details = "; ".join(f"{s['rung']}: {', '.join(s['reasons'])}" for s in skipped) or "no rungs supplied"
        raise ValueError(f"resolve_ssp_ladder: no valid SSP rung available ({details})")

    anchored = False
    anchor_offset = 0.0
    if anchor_local_c is not None:
        if anchor_depth_m is None:
            raise ValueError("resolve_ssp_ladder: anchor_local_c requires anchor_depth_m")
        selected_profile, anchor_offset = _anchor_profile_at_depth(
            selected_profile,
            local_c_m_s=float(anchor_local_c),
            anchor_depth_m=float(anchor_depth_m),
            decay_m=float(anchor_decay_m),
            local_sigma_m_s=float(anchor_sigma_m_s),
        )
        anchored = True

    return {
        "selected_rung": selected_rung,
        "profile": selected_profile,
        "skipped": skipped,
        "anchored": anchored,
        "anchor_offset_m_s": anchor_offset,
        "provenance": {
            "ladder": ["cast", "forecast", "woa23"],
            "selected_rung": selected_rung,
            "skipped": skipped,
            "anchored": anchored,
            "anchor_offset_m_s": anchor_offset,
            "max_days": float(max_days),
            "max_distance_km": float(max_distance_km),
        },
    }


# --- 4. Live multi-ping AUV dive CTD cast blending (`cast_anchor_local`, `sonar-mhu8`) ---------------


def blend_live_cast_into_profile(
    z_bins,
    c_bins,
    counts,
    z_ref,
    c_ref,
    sigma_ref=None,
    *,
    decay_m: float = 75.0,
    sample_sigma_m_s: float = 0.05,
    scale_sigma_by_counts: bool = True,
    default_sigma_ref_m_s: float = 1.0,
    min_transition_step_m: float = 10.0,
) -> dict:
    """Smoothly blend live multi-ping `built` vehicle depth-bin observations `(z_bins, c_bins, counts)`
    into a deep `pre_mission` reference profile `(z_ref, c_ref, sigma_ref)` (`cast_anchor_local`,
    closing `sonar-mhu8`).

    - Inside `[z_min, z_max]` of observed bins (`counts > 0`): exact count-weighted `c_bins` at every
      observed bin knot and linear anomaly interpolation `c_ref(z) + Delta_c(z)` between bins.
    - Outside `[z_min, z_max]`: monotone exponential offset decay `Delta_c_edge * exp(-dz / decay_m)`
      into the `pre_mission` column, eliminating the discontinuous step / false acoustic duct at the
      bottom (`z_max`) and top (`z_min`) of an AUV dive.
    - Uncertainty `sigma_m_s`: collapses to live CTD measurement sigma inside `[z_min, z_max]` and
      smoothly restores `sigma_ref` across `decay_m` outside `[z_min, z_max]`."""
    if float(decay_m) <= 0.0:
        raise ValueError(f"decay_m must be > 0 m for smooth exponential transition, got {decay_m!r}")

    zr = np.asarray(z_ref, dtype=float).reshape(-1)
    cr = np.asarray(c_ref, dtype=float).reshape(-1)
    if zr.size != cr.size or zr.size < 2 or np.any(np.diff(zr) <= 0.0):
        raise ValueError("z_ref must be strictly increasing with len(z_ref) == len(c_ref) >= 2")
    if sigma_ref is None:
        sr = np.full_like(zr, float(default_sigma_ref_m_s), dtype=float)
    else:
        sr = np.asarray(sigma_ref, dtype=float).reshape(-1)
        if sr.size == 1:
            sr = np.full_like(zr, float(sr[0]), dtype=float)
        elif sr.size != zr.size:
            raise ValueError("sigma_ref must have length 1 or len(z_ref)")

    zb_raw = np.asarray(z_bins, dtype=float).reshape(-1)
    cb_raw = np.asarray(c_bins, dtype=float).reshape(-1)
    cnt_raw = np.asarray(counts, dtype=float).reshape(-1)
    if not (zb_raw.size == cb_raw.size == cnt_raw.size):
        raise ValueError("z_bins, c_bins, and counts must have equal length")
    valid = np.isfinite(zb_raw) & np.isfinite(cb_raw) & np.isfinite(cnt_raw) & (cnt_raw > 0.0) & (zb_raw >= zr[0]) & (zb_raw <= zr[-1])
    if not np.any(valid):
        raise ValueError("blend_live_cast_into_profile: at least one valid bin with counts > 0 inside z_ref is required")

    zb_v, cb_v, cnt_v = zb_raw[valid], cb_raw[valid], cnt_raw[valid]
    order = np.argsort(zb_v, kind="mergesort")
    zb_v, cb_v, cnt_v = zb_v[order], cb_v[order], cnt_v[order]

    # Count-weighted aggregation of duplicate depth bins
    uniq_z, inv = np.unique(np.round(zb_v, 6), return_inverse=True)
    agg_cnt = np.bincount(inv, weights=cnt_v)
    agg_z = np.bincount(inv, weights=zb_v * cnt_v) / agg_cnt
    agg_c = np.bincount(inv, weights=cb_v * cnt_v) / agg_cnt
    if scale_sigma_by_counts:
        agg_sig = float(sample_sigma_m_s) / np.sqrt(np.maximum(agg_cnt, 1.0))
    else:
        agg_sig = np.full_like(agg_z, float(sample_sigma_m_s))

    z_lo, z_hi = float(agg_z[0]), float(agg_z[-1])
    anom_bins = agg_c - np.interp(agg_z, zr, cr)
    dc_lo, dc_hi = float(anom_bins[0]), float(anom_bins[-1])
    sig_lo, sig_hi = float(agg_sig[0]), float(agg_sig[-1])

    # Build a smooth knot grid: reference knots + observed bin knots + transition knots across 4 * decay_m
    step = max(min(float(decay_m) / 5.0, float(min_transition_step_m)), 1.0)
    trans_Parts = [zr, agg_z]
    if z_lo > zr[0]:
        lo_start = max(float(zr[0]), z_lo - 4.0 * float(decay_m))
        n_lo = max(int(math.ceil((z_lo - lo_start) / step)) + 1, 3)
        trans_Parts.append(np.linspace(lo_start, z_lo, n_lo))
    if z_hi < zr[-1]:
        hi_end = min(float(zr[-1]), z_hi + 4.0 * float(decay_m))
        n_hi = max(int(math.ceil((hi_end - z_hi) / step)) + 1, 3)
        trans_Parts.append(np.linspace(z_hi, hi_end, n_hi))

    knots_raw = np.sort(np.concatenate(trans_Parts))
    # Keep distinct knots (>= 1e-4 m apart), always preserving exact agg_z values
    keep_knots: list[float] = []
    for kv in knots_raw:
        if not keep_knots or kv - keep_knots[-1] > 1.0e-4:
            keep_knots.append(float(kv))
    # Snap any knot within 1e-4 m of an observed bin to exact agg_z
    z_grid = np.asarray(keep_knots, dtype=float)
    for bz in agg_z:
        near = np.abs(z_grid - bz) <= 1.0e-4
        if np.any(near):
            z_grid[near] = bz
    z_grid = np.unique(z_grid)

    c_base = np.interp(z_grid, zr, cr)
    s_base = np.interp(z_grid, zr, sr)
    c_out = np.empty_like(z_grid)
    s_out = np.empty_like(z_grid)

    below_lo = z_grid < z_lo
    above_hi = z_grid > z_hi
    inside = ~(below_lo | above_hi)

    if np.any(below_lo):
        w_lo = np.exp(-(z_lo - z_grid[below_lo]) / float(decay_m))
        c_out[below_lo] = c_base[below_lo] + dc_lo * w_lo
        s_out[below_lo] = w_lo * sig_lo + (1.0 - w_lo) * s_base[below_lo]

    if np.any(inside):
        if agg_z.size == 1:
            c_out[inside] = float(agg_c[0])
            s_out[inside] = float(agg_sig[0])
        else:
            c_out[inside] = c_base[inside] + np.interp(z_grid[inside], agg_z, anom_bins)
            s_out[inside] = np.minimum(np.interp(z_grid[inside], agg_z, agg_sig), s_base[inside])

    if np.any(above_hi):
        w_hi = np.exp(-(z_grid[above_hi] - z_hi) / float(decay_m))
        c_out[above_hi] = c_base[above_hi] + dc_hi * w_hi
        s_out[above_hi] = w_hi * sig_hi + (1.0 - w_hi) * s_base[above_hi]

    # Exact pin on observed bin knots (guards sub-ulp interpolation drift)
    for bz, bc, bsig in zip(agg_z, agg_c, agg_sig):
        hit = z_grid == bz
        c_out[hit] = bc
        s_out[hit] = bsig

    return {
        "depths_m": [float(v) for v in z_grid],
        "speeds_m_s": [float(v) for v in c_out],
        "depth_m": [float(v) for v in z_grid],
        "speed_m_s": [float(v) for v in c_out],
        "sigma_m_s": [float(v) for v in s_out],
        "span_m": [z_lo, z_hi],
        "decay_m": float(decay_m),
        "edge_offsets_m_s": [dc_lo, dc_hi],
        "bin_depths_m": [float(v) for v in agg_z],
        "bin_speeds_m_s": [float(v) for v in agg_c],
        "bin_counts": [float(v) for v in agg_cnt],
        "provenance": {
            "rung": "cast_anchor_local",
            "method": "count-weighted live depth-bin replacement inside [z_min, z_max] with exp(-dz / decay_m) anomaly transition (ours, sonar-mhu8)",
            "bins_used": int(agg_z.size),
            "total_samples": float(agg_cnt.sum()),
            "span_m": [z_lo, z_hi],
            "decay_m": float(decay_m),
            "edge_offsets_m_s": [dc_lo, dc_hi],
            "status": "ours",
        },
    }


def to_raytrace_profile(profile_dict: dict, *, water_depth_m: float | None = None):
    """Build a `gpusonar.raytrace.Profile` directly from a feed or blended profile dict."""
    from .raytrace import Profile

    d = profile_dict.get("depths_m") if "depths_m" in profile_dict else profile_dict["depth_m"]
    c = profile_dict.get("speeds_m_s") if "speeds_m_s" in profile_dict else profile_dict["speed_m_s"]
    return Profile(d, c, water_depth=water_depth_m)


# --- 5. GEBCO / EMODnet bathymetry loader -> local tangent-plane Bathymetry grid ---------------------


BathymetryGrid = bathymetry_model.Bathymetry


def _parse_esri_ascii_grid(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read an ESRI ASCII Grid (`.asc`: `ncols`, `nrows`, `xllcorner`/`xllcenter`, `yllcorner`/`yllcenter`,
    `cellsize`, optional `NODATA_value`) into `(lat_deg, lon_deg, elevation_m)`."""
    header: dict[str, float] = {}
    rows: list[list[float]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) == 2 and parts[0].lower() in (
                "ncols",
                "nrows",
                "xllcorner",
                "yllcorner",
                "xllcenter",
                "yllcenter",
                "cellsize",
                "nodata_value",
            ):
                header[parts[0].lower()] = float(parts[1])
            else:
                rows.append([float(v) for v in parts])
    ncols, nrows, cell = int(header["ncols"]), int(header["nrows"]), float(header["cellsize"])
    x0 = header["xllcenter"] if "xllcenter" in header else header["xllcorner"] + 0.5 * cell
    y0 = header["yllcenter"] if "yllcenter" in header else header["yllcorner"] + 0.5 * cell
    lon = x0 + np.arange(ncols, dtype=float) * cell
    lat = y0 + np.arange(nrows, dtype=float) * cell
    elev = np.asarray(rows, dtype=float).reshape((nrows, ncols))[::-1, :]  # top row in ASCII grid is northernmost
    if "nodata_value" in header:
        elev[np.isclose(elev, header["nodata_value"])] = np.nan
    return lat, lon, elev


def load_gebco_bathymetry(
    source: Any,
    lat_bounds: tuple[float, float] | list[float],
    lon_bounds: tuple[float, float] | list[float],
    *,
    origin_lat: float | None = None,
    origin_lon: float | None = None,
    min_water_depth_m: float = 0.0,
    clip_land: bool = True,
    allow_network: bool = False,
    timeout_s: float = 30.0,
) -> dict:
    """Load `GEBCO` / `EMODnet` bathymetry from NetCDF4/HDF5 (`lat`, `lon`, `elevation`), ESRI ASCII
    grid (`.asc`), JSON/YAML, or dict, crop to `(lat_bounds, lon_bounds)`, project to local WGS-84
    tangent-plane `(x_north_m, y_east_m, depth_m)` (`z` positive down), and emit a mapping compatible
    with `gpusonar.sim.bathymetry.make_bathymetry` / `gpusonar.sim.bathymetry.grid`."""
    lat_lo, lat_hi = float(min(lat_bounds)), float(max(lat_bounds))
    lon_lo, lon_hi = float(min(lon_bounds)), float(max(lon_bounds))
    source_desc: Any = str(source) if not isinstance(source, dict) else "in-memory dict"

    if isinstance(source, dict):
        lat = np.asarray(source.get("lat") if "lat" in source else source["latitude"], dtype=float)
        lon = np.asarray(source.get("lon") if "lon" in source else source["longitude"], dtype=float)
        if "elevation" in source:
            elev = np.asarray(source["elevation"], dtype=float)
        elif "depth_m" in source or "depth" in source:
            elev = -np.asarray(source.get("depth_m") if "depth_m" in source else source["depth"], dtype=float)
        else:
            raise ValueError("bathymetry dict requires `elevation` or `depth_m`")
    elif isinstance(source, (str, pathlib.Path)) and not _is_url(source) and pathlib.Path(source).suffix.lower() in (".asc", ".txt"):
        lat, lon, elev = _parse_esri_ascii_grid(pathlib.Path(source))
    elif isinstance(source, (str, pathlib.Path)) and not _is_url(source) and pathlib.Path(source).suffix.lower() in (".json", ".yaml", ".yml"):
        p = pathlib.Path(source)
        d = json.loads(p.read_text(encoding="utf-8")) if p.suffix.lower() == ".json" else load_yaml_mapping(p)
        return load_gebco_bathymetry(
            d,
            lat_bounds,
            lon_bounds,
            origin_lat=origin_lat,
            origin_lon=origin_lon,
            min_water_depth_m=min_water_depth_m,
            clip_land=clip_land,
        )
    else:
        import h5py

        nc_path, is_tmp = _resolve_local_path(source, allow_network=allow_network, timeout_s=timeout_s)
        try:
            with h5py.File(nc_path, "r") as hf:
                lat = _read_cf_var(hf, ("lat", "latitude", "y"))
                lon = _read_cf_var(hf, ("lon", "longitude", "x"))
                elev = _read_cf_var(hf, ("elevation", "Band1", "z", "bathymetry"))
                if elev is None:
                    dep = _read_cf_var(hf, ("depth", "depth_m"))
                    if dep is not None:
                        elev = -dep
                if lat is None or lon is None or elev is None:
                    raise ValueError(f"{nc_path}: missing `lat`, `lon`, and `elevation`/`depth` datasets")
        finally:
            if is_tmp:
                nc_path.unlink(missing_ok=True)

    if lat[0] > lat[-1]:
        lat = lat[::-1]
        elev = elev[::-1, :]
    if lon[0] > lon[-1]:
        lon = lon[::-1]
        elev = elev[:, ::-1]

    lon_lo_g = _align_lon_to_grid(lon_lo, lon)
    lon_hi_g = _align_lon_to_grid(lon_hi, lon)
    if lon_lo_g > lon_hi_g:
        lon_lo_g, lon_hi_g = lon_hi_g, lon_lo_g

    i_mask = (lat >= lat_lo - 1.0e-9) & (lat <= lat_hi + 1.0e-9)
    j_mask = (lon >= lon_lo_g - 1.0e-9) & (lon <= lon_hi_g + 1.0e-9)
    if np.count_nonzero(i_mask) < 2 or np.count_nonzero(j_mask) < 2:
        raise ValueError(
            f"GEBCO crop {lat_bounds} x {lon_bounds} matched {np.count_nonzero(i_mask)} x {np.count_nonzero(j_mask)} cells (need >= 2 x 2)"
        )
    lat_sub = lat[i_mask]
    lon_sub = lon[j_mask]
    elev_sub = elev[np.ix_(i_mask, j_mask)]

    lat0 = float(origin_lat) if origin_lat is not None else 0.5 * (float(lat_sub[0]) + float(lat_sub[-1]))
    lon0 = float(origin_lon) if origin_lon is not None else 0.5 * (float(lon_sub[0]) + float(lon_sub[-1]))
    m_rad, n_rad = _wgs84_radii_m(lat0)

    x_north_m = np.radians(lat_sub - lat0) * m_rad
    y_east_m = np.radians(lon_sub - _align_lon_to_grid(lon0, lon_sub)) * n_rad * math.cos(math.radians(lat0))

    raw_depth_m = -elev_sub
    land_mask = ~np.isfinite(raw_depth_m) | (raw_depth_m <= 0.0)
    depth_m = np.where(np.isfinite(raw_depth_m), raw_depth_m, float(min_water_depth_m))
    if clip_land:
        depth_m = np.maximum(depth_m, float(min_water_depth_m))

    wet_depths = raw_depth_m[~land_mask]
    median_wet = float(np.median(wet_depths)) if wet_depths.size > 0 else float(min_water_depth_m)

    return {
        "x": [float(v) for v in x_north_m],
        "y": [float(v) for v in y_east_m],
        "depth": [[float(v) for v in row] for row in depth_m],
        "x_north_m": [float(v) for v in x_north_m],
        "y_east_m": [float(v) for v in y_east_m],
        "depth_m": [[float(v) for v in row] for row in depth_m],
        "lat": [float(v) for v in lat_sub],
        "lon": [float(v) for v in lon_sub],
        "origin_lla": [lat0, lon0, 0.0],
        "land_mask": [[bool(v) for v in row] for row in land_mask],
        "land_fraction": float(np.mean(land_mask)),
        "median_water_depth_m": median_wet,
        "provenance": {
            "source": source_desc,
            "projection": "WGS-84 local tangent plane NED (x_north_m, y_east_m, depth_m positive down, confirmed)",
            "origin_lla": [lat0, lon0, 0.0],
            "clip_land": bool(clip_land),
            "min_water_depth_m": float(min_water_depth_m),
            "status": "confirmed",
        },
    }


def to_bathymetry_grid(bathy_dict: dict) -> BathymetryGrid:
    """Construct a `gpusonar.sim.bathymetry.Bathymetry` grid object from `load_gebco_bathymetry` output."""
    return bathymetry_model.grid(bathy_dict["x"], bathy_dict["y"], bathy_dict["depth"])


# --- 6. Hamilton (1980) / Hamilton & Bachman (1982) + CRUST1.0 seabed & basement lookup --------------


def parse_crust1_tile(source: Any, *, lat: float | None = None, lon: float | None = None) -> dict:
    """Parse a `CRUST1.0` single-point profile (`getCN1point` ASCII 8-layer + mantle table:
    `vp_km_s vs_km_s rho_g_cm3 [bottom_depth_km]`) or JSON/YAML/dict tile (`Laske et al. 2013`,
    `confirmed` 8-layer schema: water, ice, upper/middle/lower sediments, upper/middle/lower
    crystalline crust, mantle)."""
    if isinstance(source, dict):
        data = dict(source)
    else:
        p = pathlib.Path(source)
        suf = p.suffix.lower()
        if suf == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
        elif suf in (".yaml", ".yml"):
            data = load_yaml_mapping(p)
        else:
            lines = [
                ln.strip()
                for ln in p.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
            # Skip optional header line if non-numeric first token
            parsed_rows: list[list[float]] = []
            for ln in lines:
                toks = ln.replace(",", " ").split()
                try:
                    nums = [float(toks[0]), float(toks[1]), float(toks[2])]
                    if len(toks) >= 4:
                        try:
                            nums.append(float(toks[3]))
                        except ValueError:
                            pass
                    parsed_rows.append(nums)
                except (ValueError, IndexError):
                    continue
            if len(parsed_rows) < 6:
                raise ValueError(f"{p}: expected at least 6 CRUST1.0 layers (up to upper_crust), got {len(parsed_rows)}")
            layers = {}
            for idx, row in enumerate(parsed_rows[: len(CRUST1_LAYER_NAMES)]):
                lname = CRUST1_LAYER_NAMES[idx]
                # CRUST1.0 native units are km/s and g/cm3; auto-detect if already in m/s (> 50)
                vp_m_s = row[0] * 1000.0 if row[0] < 50.0 else row[0]
                vs_m_s = row[1] * 1000.0 if row[1] < 50.0 else row[1]
                rho_g_cm3 = row[2] / 1000.0 if row[2] > 20.0 else row[2]
                entry = {"vp_m_s": float(vp_m_s), "vs_m_s": float(vs_m_s), "density_g_cm3": float(rho_g_cm3)}
                if len(row) >= 4:
                    entry["bottom_depth_km"] = float(row[3])
                layers[lname] = entry
            data = {"layers": layers, "source": str(p)}

    if "tiles" in data and isinstance(data["tiles"], list):
        if lat is None or lon is None:
            tile = dict(data["tiles"][0])
        else:
            best = min(
                data["tiles"],
                key=lambda item: haversine_distance_km(float(lat), float(lon), float(item["lat"]), float(item["lon"])),
            )
            tile = dict(best)
        data = tile

    if "layers" in data and isinstance(data["layers"], dict):
        layers = data["layers"]
        uc = layers.get("upper_crust")
        if uc is None:
            raise ValueError("CRUST1.0 tile `layers` must contain `upper_crust`")
        vp = float(uc.get("vp_m_s", float(uc.get("vp_km_s", 0.0)) * 1000.0))
        vs = float(uc.get("vs_m_s", float(uc.get("vs_km_s", 0.0)) * 1000.0))
        rho = float(uc.get("density_g_cm3", uc.get("rho_g_cm3", float(uc.get("density_kg_m3", 0.0)) / 1000.0)))
        sed_thick_m = data.get("sediment_thickness_m")
        if sed_thick_m is None:
            # Compute from bottom_depth_km of lower_sediments minus water/ice if available
            water_b = layers.get("ice", layers.get("water", {})).get("bottom_depth_km")
            sed_b = layers.get("lower_sediments", {}).get("bottom_depth_km")
            if water_b is not None and sed_b is not None:
                sed_thick_m = max(0.0, (abs(float(sed_b)) - abs(float(water_b))) * 1000.0)
        return {
            "upper_crust": {"vp_m_s": vp, "vs_m_s": vs, "density_g_cm3": rho},
            "sediment_thickness_m": float(sed_thick_m) if sed_thick_m is not None else None,
            "crust_type": data.get("crust_type", "custom_tile"),
            "layers": layers,
        }

    uc = data.get("upper_crust", data)
    vp = float(uc.get("vp_m_s", float(uc.get("vp_km_s", 0.0)) * 1000.0))
    vs = float(uc.get("vs_m_s", float(uc.get("vs_km_s", 0.0)) * 1000.0))
    rho = float(uc.get("density_g_cm3", uc.get("rho_g_cm3", float(uc.get("density_kg_m3", 0.0)) / 1000.0)))
    return {
        "upper_crust": {"vp_m_s": vp, "vs_m_s": vs, "density_g_cm3": rho},
        "sediment_thickness_m": float(data["sediment_thickness_m"]) if data.get("sediment_thickness_m") is not None else None,
        "crust_type": data.get("crust_type", "custom_tile"),
    }


def lookup_seabed_and_crust(
    depth_m: float,
    *,
    sediment_class: str | None = None,
    crust1_tile: Any = None,
    lat: float | None = None,
    lon: float | None = None,
    grain_size_phi: float | None = None,
    water_sound_speed_m_s: float = 1500.0,
) -> dict:
    """Select surficial sediment and crystalline basement properties from water depth `depth_m` [m]:

    - Physiographic province split at the `200 m` shelf break (Hamilton 1980, *JASA* 68, 1313-1340;
      Hamilton and Bachman 1982, *JASA* 72, 1891-1904):
      `depth_m <= 200 m` -> `continental_terrace` (default sediment `fine_sand`, compaction gradient
      `20.0 s^-1`, default basement `crust1_continental_basement`);
      `200 m < depth_m <= 3000 m` -> `abyssal_hill` (default `silty_clay`, gradient `1.0 s^-1`,
      default basement `crust1_oceanic_basalt`);
      `depth_m > 3000 m` -> `abyssal_plain` (default `clay`, gradient `1.0 s^-1`, default basement
      `crust1_oceanic_basalt`).
    - When `grain_size_phi` is supplied, also evaluates J&R Table 5.4 (`confirmed` in-situ 38/58 kHz
      regressions) alongside `bottom.sediment_from_grain_size` (`confirmed` J&R Eqs. 11.1-11.3).
    - `crust1_tile`: `None`, a named CRUST1.0 row in `configs/sediments.yaml`, or an ASCII/JSON/dict
      `CRUST1.0` tile parsed via `parse_crust1_tile`."""
    d = float(depth_m)
    if d < 0.0:
        raise ValueError(f"depth_m must be >= 0 m, got {depth_m!r}")

    if d <= SHELF_BREAK_DEPTH_M:
        province = "continental_terrace"
        default_sed = "fine_sand"
        sed_grad_per_s = 20.0  # Hamilton (1980) / J&R Sect. 5.1.5 p. 137 (confirmed)
        default_crust_row = "crust1_continental_basement"
    elif d <= ABYSSAL_PLAIN_DEPTH_M:
        province = "abyssal_hill"
        default_sed = "silty_clay"
        sed_grad_per_s = 1.0
        default_crust_row = "crust1_oceanic_basalt"
    else:
        province = "abyssal_plain"
        default_sed = "clay"
        sed_grad_per_s = 1.0
        default_crust_row = "crust1_oceanic_basalt"

    chosen_sed = str(sediment_class) if sediment_class is not None else default_sed
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sed_refl = bottom_model.sediment_reflection(chosen_sed)
        sed_half = bottom_model.halfspace(chosen_sed, float(water_sound_speed_m_s))
        sed_is_refl_only = bottom_model.is_reflection_only(chosen_sed)
        sed_full = None if sed_is_refl_only else bottom_model.sediment(chosen_sed)

    regressions = None
    if grain_size_phi is not None:
        mz = float(grain_size_phi)
        # Jackson & Richardson (2007) Table 5.4 p. 140 & Fig. 5.18 p. 158 (confirmed in 01_sediment_properties.md)
        vpr_insitu = 1.190 - 0.03956 * mz + 1.9476e-3 * mz * mz
        k_db_m_khz = 0.697 * math.exp(-0.183 * mz)
        vs_surf_m_s = max(5.0, 141.0 - 16.65 * mz + 0.455 * mz * mz)
        rho_g_cm3_jr = 2.17 - 0.082 * mz
        regressions = {
            "grain_size_phi": mz,
            "jr2007_insitu_speed_ratio": float(vpr_insitu),
            "jr2007_insitu_attenuation_db_m_khz": float(k_db_m_khz),
            "jr2007_surficial_shear_m_s": float(vs_surf_m_s),
            "jr2007_bulk_density_g_cm3": float(rho_g_cm3_jr),
            "apl_grain_size_model": bottom_model.sediment_from_grain_size(mz) if -1.0 <= mz <= 9.0 else None,
            "status": "confirmed (Jackson and Richardson 2007 Table 5.4, Fig. 5.18, Eq. 5.14)",
        }

    sed_thickness_m: float | None = None
    if crust1_tile is None or (isinstance(crust1_tile, str) and crust1_tile in ("crust1_oceanic_basalt", "crust1_continental_basement")):
        basement_name = str(crust1_tile) if isinstance(crust1_tile, str) else default_crust_row
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            b_refl = bottom_model.sediment_reflection(basement_name)
            b_half = bottom_model.halfspace(basement_name, 1500.0)
        basement = {
            "name": basement_name,
            "vp_m_s": float(b_half["speed"]),
            "vs_m_s": float(b_half.get("shear_speed", 0.0)),
            "density_g_cm3": float(b_refl["rho"]),
            "density_kg_m3": float(b_refl["rho"] * 1000.0),
            "rho": float(b_refl["rho"]),
            "nu": float(b_half["speed"] / float(water_sound_speed_m_s)),
            "nu_t": float(b_half.get("shear_speed", 0.0) / float(water_sound_speed_m_s)),
            "delta": float(b_refl["delta"]),
            "delta_t": float(b_refl.get("delta_t", 0.0)),
            "attenuation_db_per_wavelength": float(b_half["attenuation"]),
            "shear_attenuation_db_per_wavelength": float(b_half.get("shear_attenuation", 0.0)),
        }
        crust_source = f"configs/sediments.yaml:{basement_name} (Laske et al. 2013 CRUST1.0, confirmed V_p/V_s/rho)"
    else:
        parsed = parse_crust1_tile(crust1_tile, lat=lat, lon=lon)
        uc = parsed["upper_crust"]
        sed_thickness_m = parsed.get("sediment_thickness_m")
        basement_name = f"crust1_tile:{parsed.get('crust_type', 'custom')}"
        delta_p = 0.10 / bottom_model.DB_PER_WAVELENGTH
        delta_s = 0.20 / bottom_model.DB_PER_WAVELENGTH
        basement = {
            "name": basement_name,
            "vp_m_s": float(uc["vp_m_s"]),
            "vs_m_s": float(uc["vs_m_s"]),
            "density_g_cm3": float(uc["density_g_cm3"]),
            "density_kg_m3": float(uc["density_g_cm3"] * 1000.0),
            "rho": float(uc["density_g_cm3"]),
            "nu": float(uc["vp_m_s"] / float(water_sound_speed_m_s)),
            "nu_t": float(uc["vs_m_s"] / float(water_sound_speed_m_s)),
            "delta": float(delta_p),
            "delta_t": float(delta_s),
            "attenuation_db_per_wavelength": 0.10,
            "shear_attenuation_db_per_wavelength": 0.20,
        }
        crust_source = "CRUST1.0 tile (Laske et al. 2013, confirmed 8-layer schema; attenuations via secondary Hamilton 1980)"

    return {
        "depth_m": d,
        "province": province,
        "shelf_break_depth_m": SHELF_BREAK_DEPTH_M,
        "sediment_name": chosen_sed,
        "sediment_reflection": sed_refl,
        "sediment_halfspace": sed_half,
        "sediment_scattering": sed_full,
        "sediment_gradient_per_s": sed_grad_per_s,
        "sediment_thickness_m": sed_thickness_m,
        "regressions": regressions,
        "basement_name": basement_name,
        "basement": basement,
        "provenance": {
            "province_rule": "Hamilton (1980) / Hamilton and Bachman (1982) 200 m continental-terrace vs abyssal split (ours: default class mapping)",
            "sediment_source": f"configs/sediments.yaml:{chosen_sed}",
            "basement_source": crust_source,
            "status": "confirmed (CRUST1.0 V_p/V_s/rho and sediment table); via secondary / ours (basement delta/delta_t and default province class)",
        },
    }


def build_environment_config(
    name: str,
    *,
    ssp_profile: dict,
    water_depth_m: float | None = None,
    seabed: dict | None = None,
    bathymetry: dict | None = None,
    wind_speed_m_s: float = 5.0,
    shipping: float = 0.5,
    reference_depth_m: float = 0.0,
) -> dict:
    """Assemble a canonical `gpusonar.environment` configuration mapping (`FIELDS`-compliant) from
    feed outputs so `gpusonar.environment.problems([cfg]) == []` and `gpusonar.environment.resolve(cfg, strict=True)`
    runs cleanly."""
    depths = [float(v) for v in (ssp_profile.get("depths_m") or ssp_profile["depth_m"])]
    speeds = [float(v) for v in (ssp_profile.get("speeds_m_s") or ssp_profile["speed_m_s"])]
    if water_depth_m is None:
        if bathymetry is not None and bathymetry.get("median_water_depth_m", 0.0) > 0.0:
            water_depth_m = float(bathymetry["median_water_depth_m"])
        else:
            water_depth_m = float(depths[-1])
    w_depth = float(water_depth_m)
    if depths[0] > 0.0:
        depths = [0.0] + depths
        speeds = [speeds[0]] + speeds
    if depths[-1] < w_depth:
        depths = depths + [w_depth]
        speeds = speeds + [speeds[-1]]

    ref_z = float(reference_depth_m)
    c_ref = float(np.interp(ref_z, depths, speeds))
    env_cfg: dict[str, Any] = {
        "name": str(name),
        "water_depth_m": w_depth,
        "profile": {"depth_m": depths, "speed_m_s": speeds},
        "sound_speed_m_s": c_ref,
        "ph": float(ssp_profile.get("pH", 8.0)),
        "reference_depth_m": ref_z,
        "wind_speed_m_s": float(wind_speed_m_s),
        "shipping": float(shipping),
        "absorption": "francois_garrison",
        "illustrative": False,
    }
    z_orig = ssp_profile.get("depths_m") or ssp_profile["depth_m"]
    if ssp_profile.get("temperature_c"):
        t_arr = ssp_profile["temperature_c"]
        env_cfg["temperature_c"] = (
            float(np.interp(ref_z, z_orig, t_arr)) if len(t_arr) == len(z_orig) else float(t_arr[0])
        )
    if ssp_profile.get("salinity_psu"):
        s_arr = ssp_profile["salinity_psu"]
        env_cfg["salinity_psu"] = (
            float(np.interp(ref_z, z_orig, s_arr)) if len(s_arr) == len(z_orig) else float(s_arr[0])
        )
    if seabed is not None and seabed.get("sediment_name"):
        env_cfg["bottom"] = str(seabed["sediment_name"])
    if bathymetry is not None and bathymetry.get("origin_lla"):
        env_cfg["frame_origin_lla"] = [float(v) for v in bathymetry["origin_lla"]]
    elif ssp_profile.get("lat") is not None and ssp_profile.get("lon") is not None:
        env_cfg["frame_origin_lla"] = [float(ssp_profile["lat"]), float(ssp_profile["lon"]), 0.0]

    prov = ssp_profile.get("provenance") or {}
    note_parts = [f"SSP rung: {prov.get('rung', 'feed')} ({ssp_profile.get('equation', 'mackenzie')})"]
    if seabed is not None:
        note_parts.append(
            f"seabed: {seabed['sediment_name']} ({seabed['province']}), basement: {seabed['basement_name']}"
        )
    env_cfg["note"] = "; ".join(note_parts)
    if "temperature_c" in env_cfg:
        env_cfg["overrides"] = {
            "sound_speed_m_s": "interpolated from resolved profile (TEOS-10 or blended cast may differ slightly from surface Mackenzie)"
        }
    return env_cfg
