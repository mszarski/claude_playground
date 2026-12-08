"""Building an environment in Python: profile factories, a seabed catalogue and a builder (opt-in; sonar-z5oc).

The suite has ONE environment model: the mapping of `gpusonar.environment.FIELDS`, read from YAML (configs/environments/,
a scenario's `environment:`) and resolved by `environment.resolve`. Nothing here is a second model. `build` assembles the
same mapping from Python values, checks it with `environment.problems`, and returns it; what it returns resolves,
field for field, to what the equivalent YAML resolves to (tests/python/test_envbuild.py). The hand-off functions
(`propagation_options`, `ocean`, `scenario`) do not re-derive anything: they call the scenario layer
(`environment.apply_to_scenario`), so a tier, Bellhop or a scenario gets exactly what a YAML scenario would give it.

    from gpusonar import envbuild as eb
    env = eb.build("deep_munk", water_depth_m=5000.0, water=eb.munk(), bottom=eb.seabed("clay"), wind_speed_m_s=7.0)
    ocean = eb.ocean(env)                       # a sim.bellhop.OceanEnvironment, as `fidelity: eigenray` builds it
    cfg = eb.scenario(env, "fls_basic")         # a shipped scenario on this site, loaded as the YAML path loads it

Profile factories return a FRAGMENT of the mapping (the fields that describe the water), handed to `build(water=...)`:
`isovelocity`, `pairs`, `munk`, `linear`, `from_temperature_salinity` (Mackenzie 1981, TEOS-10 75-term polynomial,
Medwin 1975, Del Grosso 1974 or Chen-Millero/UNESCO in Wong and Zhu's 1995 ITS-90 form), `by_range` (a matrix over depth and range) and `stacked_casts` (casts at different ranges, put on one
depth grid). `sample_profile` evaluates a profile with a choice of interpolation (linear, n2-linear, PCHIP, spline:
the four Bellhop offers, `sim.bellhop.OceanEnvironment.ssp_interpolation`).

Sources (status words of docs/REFERENCES.md):
- Munk profile: the tree's `sim.bellhop.munk_profile` (Acoustics Toolbox munk.f90 constants; Munk 1974 not opened).
- Mackenzie (1981): `acoustics.sound_speed` (as its docstring says). TEOS-10 75-term polynomial: `environment_feeds`
  (Roquet et al. 2015, via secondary through GSW Table K.1; D-299 to D-303, D-315).
- Medwin (1975): V = 1449.2 + 4.6 T - 0.055 T^2 + 0.00029 T^3 + (1.34 - 0.01 T)(S - 35) + 0.016 z, as printed in
  Jackson and Richardson (2007) eq. (4.26), p. 121 (confirmed there; Medwin's paper not opened: via secondary), with
  its stated agreement: within 1 m/s of Chen-Millero for 0-40 deg C, 0-40 PSU, 0-500 m.
- Del Grosso (1974), `formula="del_grosso"` (sonar-zbnm): the 19 terms as printed in Jackson and Richardson (2007)
  eq. (B.5), pp. 459-460 (confirmed there, read 2026-12-08 in the owner's copy; Del Grosso's paper not opened: via
  secondary). The print says P is "absolute pressure (i.e., includes atmospheric pressure) (kg m^-2)"; the unit must
  be kg/cm^2 (the same page and section speak of "500 kg cm^-2 (> 5000 m)"). Which pressure is meant is NOT settled
  here: the default `del_grosso_pressure="gauge"` (sea pressure, Saunders 1981 depth -> dbar, / 9.80665 dbar per
  kg/cm^2) is ours, chosen because it agrees with the tree's TEOS-10 polynomial within 0.04 m/s at 10 deg C, 35 PSU,
  0-1000 m and keeps the book's own statement on the same page ("less than 0.1 m s^-1" from the thermodynamic
  equations in shallow water), where the printed absolute pressure gives 0.13-0.16 m/s (computed,
  tests/python/test_envbuild.py); `del_grosso_pressure="absolute"` adds one standard atmosphere (10.1325 dbar) as
  printed. No published check value of Del Grosso's was read.
  Owner's decision (2026-12-08, sonar-umqd): the default stays `"gauge"`, with this note on the reference: the book
  (Jensen et al. 2011, App. B.5, the source D-382 names for this form; the same 19 terms as Jackson and Richardson
  2007 eq. (B.5)) prints "absolute" pressure; gauge (sea) pressure is kept because it agrees with the tree's TEOS-10
  75-term polynomial (`environment_feeds.seawater_sound_speed`, via secondary), whose pressure input is sea pressure.
  The TEOS-10 manual itself was not read (its host was not reachable from this machine, 2026-12-08): that TEOS-10
  takes sea pressure is via secondary, not confirmed.
- Chen and Millero (1977) / UNESCO, `formula="chen_millero"` (sonar-z25q): the form of Wong and Zhu (1995), J. Acoust.
  Soc. Am. 97 (3), 1732-1736, eq. (1) with the ITS-90 coefficients of their Table I (p. 1733), confirmed (read in the
  owner's copy, 2026-12-08; docs/references/sound_speed_chen_millero_wong_zhu.md). Units as Wong and Zhu state them:
  c in m/s, S in PSU, t in deg C (ITS-90), P in bars; their Figs. 1-4 label "Pressure = 101.325 kPa (0 bars)", so
  P = 0 is one atmosphere: P is sea (gauge) pressure, here Saunders (1981) depth -> dbar / 10. Valid, as Wong and Zhu
  print it (p. 1733), for 0-40 PSU, 0-40 deg C, 0-1000 bars: outside that a warning is raised (`ChenMilleroRangeWarning`).
  Held to every value of their Table III (p. 1735; 220 values, 3 decimals) in tests/python/test_envbuild.py.
  `formula="chen_millero_ipts68"`: the original coefficients of Chen and Millero (1977), J. Acoust. Soc. Am. 62 (5),
  1129-1135, eqs. (3), (4a)-(4c) and (5) combined as they state (p. 1132), on the IPTS-68 scale (t is read as t68; no
  conversion is made), confirmed (read in the owner's copy); P "applied pressure" with "zero (1 atm)" (p. 1132), bars.
  Held to their Tables II and IV (p. 1132-1133, 2 decimals).
- Seabed catalogue: every value is the tree's own row of configs/sediments.yaml with that row's source and status
  (moraine, chalk, limestone: Jensen, Kuperman, Porter and Schmidt 2011, Table 1.3, confirmed; sonar-z25q);
  the mapping of a common name to a row is ours (`SEABED_CATALOGUE`).
- Rough surface from wind: `sim.scene.wave_components` (a Pierson-Moskowitz spectrum sampled in wave trains; the
  `sea_surface` scene item), frozen and cut along one line.
"""

from __future__ import annotations

import copy

import numpy as np

from . import environment as _env

# --- the water ------------------------------------------------------------------------------------------------

SOUND_SPEED_FORMULAS = ("mackenzie", "teos10_poly", "medwin", "del_grosso", "chen_millero", "chen_millero_ipts68", "leroy_2008")
DEL_GROSSO_PRESSURES = ("gauge", "absolute")
DBAR_PER_KG_CM2 = 9.80665          # 1 kgf/cm^2 = 98.0665 kPa (definition of the kilogram-force)
STANDARD_ATMOSPHERE_DBAR = 10.1325  # 101.325 kPa (definition)
INTERPOLATIONS = ("linear", "n2linear", "pchip", "spline")
BELLHOP_SSP_OPTION = {"linear": "C", "n2linear": "N", "pchip": "P", "spline": "S"}


def isovelocity(sound_speed_m_s: float) -> dict:
    """Isovelocity water: {sound_speed_m_s}."""
    return {"sound_speed_m_s": float(sound_speed_m_s)}


def pairs(depth_m, speed_m_s) -> dict:
    """A profile from depth-speed pairs: {profile: {depth_m, speed_m_s}}."""
    z, c = [float(v) for v in depth_m], [float(v) for v in speed_m_s]
    if len(z) != len(c) or len(z) < 2:
        raise ValueError("pairs: give two depths or more and one speed per depth")
    return {"profile": {"depth_m": z, "speed_m_s": c}}


def munk(axis_depth_m: float = 1300.0, axis_speed_m_s: float = 1500.0, points: int = 51) -> dict:
    """The canonical Munk profile as the YAML family writes it ({family: munk, ...}): sampled to the water depth when
    the environment is resolved (`environment.profile_arrays`, `sim.bellhop.munk_profile`)."""
    return {"profile": {"family": "munk", "axis_depth_m": float(axis_depth_m), "axis_speed_m_s": float(axis_speed_m_s), "points": int(points)}}


def linear(surface_speed_m_s: float, gradient_per_s: float) -> dict:
    """A linear profile ({family: linear, ...}): c(z) = c0 + g z."""
    return {"profile": {"family": "linear", "surface_speed_m_s": float(surface_speed_m_s), "gradient_per_s": float(gradient_per_s)}}


def medwin_sound_speed(temperature_c, salinity_psu=35.0, depth_m=0.0):
    """Medwin (1975) as printed in Jackson and Richardson (2007) eq. (4.26) (confirmed there; via secondary):
    1449.2 + 4.6 T - 0.055 T^2 + 0.00029 T^3 + (1.34 - 0.01 T)(S - 35) + 0.016 z (m/s; deg C, PSU, m)."""
    t, s, z = (np.asarray(v, dtype=float) for v in (temperature_c, salinity_psu, depth_m))
    out = 1449.2 + 4.6 * t - 0.055 * t**2 + 0.00029 * t**3 + (1.34 - 0.01 * t) * (s - 35.0) + 0.016 * z
    return float(out) if out.ndim == 0 else out


def del_grosso_sound_speed(temperature_c, salinity_psu=35.0, pressure_kg_cm2=0.0):
    """Del Grosso (1974), the 19 terms of Jackson and Richardson (2007) eq. (B.5), pp. 459-460 (confirmed there; Del
    Grosso's paper not opened: via secondary), m/s, T in deg C, S in ppt, P in kg/cm^2 (which pressure: see
    `sound_speed`'s `del_grosso_pressure` and the module docstring). Valid, as the book says (p. 459), for 33-38 ppt;
    it deteriorates outside that and for pure water under pressure."""
    t, s, p = (np.asarray(v, dtype=float) for v in (temperature_c, salinity_psu, pressure_kg_cm2))
    out = (1402.392 + 5.01109398873 * t - 5.50946843172e-2 * t**2 + 2.2153596924e-4 * t**3
           + 1.32952290781 * s + 1.28955756844e-4 * s**2
           + 0.156059257041 * p + 2.44998688441e-5 * p**2 - 8.83392332513e-9 * p**3
           - 1.27562783426e-2 * t * s + 6.35191613389e-3 * t * p
           + 2.65484716608e-8 * t**2 * p**2 - 1.59349479045e-6 * t * p**2
           + 5.22116437235e-10 * t * p**3 - 4.38031096213e-7 * t**3 * p
           - 1.61674495909e-9 * s**2 * p**2 + 9.6840315641e-5 * t**2 * s
           + 4.85639620015e-6 * t * s**2 * p - 3.40597039004e-4 * t * s * p)
    return float(out) if out.ndim == 0 else out


# Chen and Millero (1977) / UNESCO in the form of Wong and Zhu (1995) eq. (1):
#   c = Cw(t,P) + A(t,P) S + B(t,P) S^(3/2) + D(t,P) S^2, Cw = sum_ij C_ij t^j P^i, A = sum_ij A_ij t^j P^i,
#   B = B00 + B01 t + (B10 + B11 t) P, D = D00 + D10 P;  c m/s, S PSU, t deg C, P bars (gauge: 0 bars = 101.325 kPa).
# Each coefficient row is [P^i][t^j]. ITS-90: Wong and Zhu (1995) Table I, p. 1733 (confirmed).
CHEN_MILLERO_ITS90 = {
    "C": ((1402.388, 5.03830, -5.81090e-2, 3.3432e-4, -1.47797e-6, 3.1419e-9),
          (0.153563, 6.8999e-4, -8.1829e-6, 1.3632e-7, -6.1260e-10),
          (3.1260e-5, -1.7111e-6, 2.5986e-8, -2.5353e-10, 1.0415e-12),
          (-9.7729e-9, 3.8513e-10, -2.3654e-12)),
    "A": ((1.389, -1.262e-2, 7.166e-5, 2.008e-6, -3.21e-8),
          (9.4742e-5, -1.2583e-5, -6.4928e-8, 1.0515e-8, -2.0142e-10),
          (-3.9064e-7, 9.1061e-9, -1.6009e-10, 7.994e-12),
          (1.100e-10, 6.651e-12, -3.391e-13)),
    "B": ((-1.922e-2, -4.42e-5), (7.3637e-5, 1.7950e-7)),
    "D": ((1.727e-3,), (-7.9836e-6,)),
}
# IPTS-68: Chen and Millero (1977), the pure-water eq. (3) (p. 1130) for C, eq. (5) (p. 1132) for the P = 0 rows of
# A, B, D and eqs. (4a)-(4c) (p. 1132) for their pressure rows (confirmed; the combination is theirs, p. 1132).
CHEN_MILLERO_IPTS68 = {
    "C": ((1402.388, 5.03711, -5.80852e-2, 3.3420e-4, -1.47800e-6, 3.1464e-9),
          (0.153563, 6.8982e-4, -8.1788e-6, 1.3621e-7, -6.1185e-10),
          (3.1260e-5, -1.7107e-6, 2.5974e-8, -2.5335e-10, 1.0405e-12),
          (-9.7729e-9, 3.8504e-10, -2.3643e-12)),
    "A": ((1.389, -1.262e-2, 7.164e-5, 2.006e-6, -3.21e-8),
          (9.4742e-5, -1.2580e-5, -6.4885e-8, 1.0507e-8, -2.0122e-10),
          (-3.9064e-7, 9.1041e-9, -1.6002e-10, 7.988e-12),
          (1.100e-10, 6.649e-12, -3.389e-13)),
    "B": ((-1.922e-2, -4.42e-5), (7.3637e-5, 1.7945e-7)),
    "D": ((1.727e-3,), (-7.9836e-6,)),
}
CHEN_MILLERO_RANGE = {"salinity_psu": (0.0, 40.0), "temperature_c": (0.0, 40.0), "pressure_bar": (0.0, 1000.0)}
BAR_PER_DBAR = 0.1


class ChenMilleroRangeWarning(UserWarning):
    """Chen-Millero / UNESCO evaluated outside 0-40 PSU, 0-40 deg C, 0-1000 bars (Wong and Zhu 1995, p. 1733)."""


def _poly2(rows, t, p):
    out = 0.0
    for i, row in enumerate(rows):
        out = out + p**i * sum(c * t**j for j, c in enumerate(row))
    return out


def chen_millero_sound_speed(temperature_c, salinity_psu=35.0, pressure_bar=0.0, scale: str = "its90"):
    """Chen-Millero / UNESCO sound speed (m/s): Wong and Zhu (1995) eq. (1) with their Table I ITS-90 coefficients
    (`scale="its90"`, t is t90) or Chen and Millero's (1977) own IPTS-68 coefficients (`scale="ipts68"`, t is t68). S in
    PSU, P in bars of sea (gauge) pressure, 0 at one atmosphere. Warns (ChenMilleroRangeWarning) outside the printed
    range 0-40 PSU, 0-40 deg C, 0-1000 bars; evaluates the polynomial there all the same."""
    import warnings
    co = {"its90": CHEN_MILLERO_ITS90, "ipts68": CHEN_MILLERO_IPTS68}.get(scale)
    if co is None:
        raise ValueError(f"scale {scale!r}: its90 (Wong and Zhu 1995) or ipts68 (Chen and Millero 1977)")
    t, s, p = (np.asarray(v, dtype=float) for v in (temperature_c, salinity_psu, pressure_bar))
    for name, v in (("salinity_psu", s), ("temperature_c", t), ("pressure_bar", p)):
        lo, hi = CHEN_MILLERO_RANGE[name]
        if np.any(v < lo) or np.any(v > hi):
            warnings.warn(f"Chen-Millero: {name} outside its printed range {lo:g}-{hi:g} (Wong and Zhu 1995, p. 1733)",
                          ChenMilleroRangeWarning, stacklevel=2)
    out = (_poly2(co["C"], t, p) + _poly2(co["A"], t, p) * s + _poly2(co["B"], t, p) * np.abs(s) ** 1.5
           + _poly2(co["D"], t, p) * s**2)
    out = np.asarray(out, dtype=float)
    return float(out) if out.ndim == 0 else out


# Del Grosso (1974) NRL II on ITS-90: Wong and Zhu (1995) eq. (2) with the coefficients of their Table II, p. 1733
# (confirmed; sonar-z25q). Same 19 terms as `del_grosso_sound_speed` (Del Grosso 1974 p. 1084, IPTS-68); P in kg/cm^2
# gauge as Del Grosso states it ("P is in kilograms per square centimeter gauge", p. 1084). Wong and Zhu's Table IV
# check values are printed against P in bars: they convert with 1 bar = 1.019716 kg/cm^2 (p. 1732).
DEL_GROSSO_ITS90 = (1402.392, 0.5012285e1, -0.551184e-1, 0.221649e-3, 0.1329530e1, 0.1288598e-3, 0.1560592, 0.2449993e-4,
                    -0.8833959e-8, -0.1275936e-1, 0.6353509e-2, 0.2656174e-7, -0.1593895e-5, 0.5222483e-9, -0.4383615e-6,
                    -0.1616745e-8, 0.9688441e-4, 0.4857614e-5, -0.3406824e-3)
KG_CM2_PER_BAR = 1.019716          # Wong and Zhu (1995) p. 1732


def del_grosso_its90_sound_speed(temperature_c, salinity_psu=35.0, pressure_kg_cm2=0.0):
    """Del Grosso's NRL II on ITS-90 (Wong and Zhu 1995 Table II; confirmed), m/s; t90 deg C, S ppt, P kg/cm^2 gauge.
    Terms in the order of Wong and Zhu's eq. (2): C000, Ct1-3, Cs1-2, Cp1-3, Cst, CtP, Ct2P2, CtP2, CtP3, Ct3P, Cs2P2,
    Ct2S, Cs2tP, CtSP."""
    t, s, p = (np.asarray(v, dtype=float) for v in (temperature_c, salinity_psu, pressure_kg_cm2))
    k = DEL_GROSSO_ITS90
    out = (k[0] + k[1] * t + k[2] * t**2 + k[3] * t**3 + k[4] * s + k[5] * s**2 + k[6] * p + k[7] * p**2 + k[8] * p**3
           + k[9] * s * t + k[10] * t * p + k[11] * t**2 * p**2 + k[12] * t * p**2 + k[13] * t * p**3 + k[14] * t**3 * p
           + k[15] * s**2 * p**2 + k[16] * t**2 * s + k[17] * s**2 * t * p + k[18] * t * s * p)
    return float(out) if out.ndim == 0 else out


# Leroy, Robinson and Goldsmith (2008), J. Acoust. Soc. Am. 124 (5), 2774-2782, eq. (2), p. 2779 (confirmed; sonar-z25q):
# T deg C (ITS-90; their eq. (1): T90 = 0.99975 T68), S per mil, Z depth in m, Phi latitude in deg. Stated: within
# +-0.2 m/s of NRL II (S > 30) or of the Belogol'skii-UNESCO merged equation (lower salinity) in all oceans and seas
# below 42 per mil (pp. 2775, 2781); hot brine spots excluded.
LEROY_2008_RANGE = {"temperature_c": (-2.0, 35.0), "salinity_psu": (0.0, 42.0), "depth_m": (0.0, 12000.0), "lat_deg": (-90.0, 90.0)}


class Leroy2008RangeWarning(UserWarning):
    """Leroy et al. (2008) evaluated outside the seawater it was fitted to (S above 42 per mil, depth beyond 12 km, T
    outside -2 to 35 deg C: the ranges of their Fig. 1 and Tables II-V)."""


def leroy_2008_sound_speed(temperature_c, salinity_psu=35.0, depth_m=0.0, lat_deg=30.0):
    """Leroy et al. (2008) eq. (2), m/s. Warns (Leroy2008RangeWarning) outside the fitted water; evaluates anyway."""
    import warnings
    t, s, z, lat = (np.asarray(v, dtype=float) for v in (temperature_c, salinity_psu, depth_m, lat_deg))
    for name, v in (("temperature_c", t), ("salinity_psu", s), ("depth_m", z), ("lat_deg", lat)):
        lo, hi = LEROY_2008_RANGE[name]
        if np.any(v < lo) or np.any(v > hi):
            warnings.warn(f"Leroy et al. (2008): {name} outside {lo:g} to {hi:g}", Leroy2008RangeWarning, stacklevel=2)
    out = (1402.5 + 5.0 * t - 5.44e-2 * t**2 + 2.1e-4 * t**3 + 1.33 * s - 1.23e-2 * s * t + 8.7e-5 * s * t**2
           + 1.56e-2 * z + 2.55e-7 * z**2 - 7.3e-12 * z**3 + 1.2e-6 * z * (lat - 45.0) - 9.5e-13 * t * z**3
           + 3e-7 * t**2 * z + 1.43e-5 * s * z)
    return float(out) if out.ndim == 0 else out

def sound_speed(temperature_c, salinity_psu=35.0, depth_m=0.0, formula: str = "mackenzie", lat_deg: float = 30.0,
                del_grosso_pressure: str = "gauge"):
    """Sound speed (m/s) by a named formula: `mackenzie` (acoustics.sound_speed), `teos10_poly`
    (environment_feeds.seawater_sound_speed), `medwin`, `chen_millero` (Wong and Zhu 1995, ITS-90; sea pressure in bars),
    `chen_millero_ipts68` (Chen and Millero 1977 as printed, IPTS-68), `leroy_2008` (Leroy et al. 2008 eq. (2), depth and
    `lat_deg` directly) or `del_grosso` (depth -> sea pressure by Saunders 1981 at
    `lat_deg`, in kg/cm^2; `del_grosso_pressure` "gauge" (ours, the default) or "absolute" (plus one atmosphere, as
    J&R print it)). Note on the reference (owner, 2026-12-08, sonar-umqd): the book (Jensen et al. 2011, App. B.5)
    prints "absolute"; gauge stays the default because it agrees with the tree's TEOS-10 75-term polynomial, which
    takes sea pressure (via secondary; the TEOS-10 manual was not read)."""
    if formula == "medwin":
        return medwin_sound_speed(temperature_c, salinity_psu, depth_m)
    if formula == "del_grosso":
        if del_grosso_pressure not in DEL_GROSSO_PRESSURES:
            raise ValueError(f"del_grosso_pressure {del_grosso_pressure!r}: one of {', '.join(DEL_GROSSO_PRESSURES)}")
        from .environment_feeds import pressure_from_depth_dbar
        p_dbar = np.asarray(pressure_from_depth_dbar(depth_m, lat_deg), dtype=float)
        if del_grosso_pressure == "absolute":
            p_dbar = p_dbar + STANDARD_ATMOSPHERE_DBAR
        return del_grosso_sound_speed(temperature_c, salinity_psu, p_dbar / DBAR_PER_KG_CM2)
    if formula == "leroy_2008":                   # depth and latitude directly (no pressure conversion)
        return leroy_2008_sound_speed(temperature_c, salinity_psu, depth_m, lat_deg)
    if formula in ("chen_millero", "chen_millero_ipts68"):
        from .environment_feeds import pressure_from_depth_dbar
        p_bar = np.asarray(pressure_from_depth_dbar(depth_m, lat_deg), dtype=float) * BAR_PER_DBAR
        return chen_millero_sound_speed(temperature_c, salinity_psu, p_bar, "its90" if formula == "chen_millero" else "ipts68")
    if formula not in SOUND_SPEED_FORMULAS:
        raise ValueError(f"formula {formula!r}: one of {', '.join(SOUND_SPEED_FORMULAS)}")
    from .environment_feeds import seawater_sound_speed
    return seawater_sound_speed(temperature_c, salinity_psu, depth_m, lat_deg=lat_deg, equation=formula)


def from_temperature_salinity(depth_m, temperature_c, salinity_psu, formula: str = "mackenzie", lat_deg: float = 30.0) -> dict:
    """A profile from a temperature and salinity cast (equal-length lists, or scalars for a uniform water column), by
    `formula`. Returns {profile} and the surface temperature and salinity (absorption reads them; `resolve` then takes
    the sound speed at the reference depth from the profile, not from the formula)."""
    z = np.asarray(depth_m, dtype=float)
    t = np.broadcast_to(np.asarray(temperature_c, dtype=float), z.shape)
    s = np.broadcast_to(np.asarray(salinity_psu, dtype=float), z.shape)
    c = np.asarray(sound_speed(t, s, z, formula, lat_deg), dtype=float)
    out = pairs(z, c)
    out["temperature_c"], out["salinity_psu"] = float(t[0]), float(s[0])
    return out


def by_range(range_m, depth_m, speed_m_s) -> dict:
    """Water that changes with range: a matrix speed[n_range][n_depth] on one depth grid
    ({profiles_by_range: [...]}: Bellhop's 2-D field; the first range is 0, the local profile)."""
    r, z = [float(v) for v in range_m], [float(v) for v in depth_m]
    c = np.asarray(speed_m_s, dtype=float)
    if c.shape != (len(r), len(z)):
        raise ValueError(f"by_range: speed_m_s must be [n_range={len(r)}][n_depth={len(z)}], got {c.shape}")
    return {"profiles_by_range": [{"range_m": ri, "depth_m": list(z), "speed_m_s": [float(v) for v in row]} for ri, row in zip(r, c)]}


def stacked_casts(casts, depth_grid_m=None, interpolation: str = "linear") -> dict:
    """Casts at different ranges, [(range_m, depth_m, speed_m_s), ...], on one depth grid (the union of their depths
    unless `depth_grid_m` is given), each resampled by `interpolation` (`sample_profile`). Every cast must reach the
    deepest grid depth: nothing is extended (as `profiles_by_range` demands)."""
    casts = sorted(((float(r), np.asarray(z, dtype=float), np.asarray(c, dtype=float)) for r, z, c in casts), key=lambda x: x[0])
    grid = np.unique(np.concatenate([z for _, z, _ in casts])) if depth_grid_m is None else np.asarray(depth_grid_m, dtype=float)
    for r, z, _ in casts:
        if z[0] > grid[0] + 1e-9 or z[-1] < grid[-1] - 1e-9:
            raise ValueError(f"stacked_casts: the cast at {r:g} m covers {z[0]:g} to {z[-1]:g} m and the grid {grid[0]:g} to {grid[-1]:g} m; nothing is extended")
    return by_range([r for r, _, _ in casts], grid, [sample_profile(z, c, grid, interpolation) for _, z, c in casts])


def sample_profile(depth_m, speed_m_s, at_m, interpolation: str = "linear"):
    """The profile through (depth, speed) evaluated at `at_m`: `linear` in c, `n2linear` (linear in 1/c^2, the
    index of refraction squared), `pchip` (scipy PchipInterpolator) or `spline` (scipy CubicSpline, natural ends).
    The four are Bellhop's C, N, P and S options (Acoustics Toolbox EnvironmentalFile.htm, TOPOPT(1:1), read)."""
    z, c, q = np.asarray(depth_m, float), np.asarray(speed_m_s, float), np.asarray(at_m, float)
    if interpolation == "linear":
        return np.interp(q, z, c)
    if interpolation == "n2linear":
        return 1.0 / np.sqrt(np.interp(q, z, 1.0 / c**2))
    from scipy import interpolate
    if interpolation == "pchip":
        return interpolate.PchipInterpolator(z, c, extrapolate=True)(q)
    if interpolation == "spline":
        return interpolate.CubicSpline(z, c, bc_type="natural")(q)
    raise ValueError(f"interpolation {interpolation!r}: one of {', '.join(INTERPOLATIONS)}")


# --- the seabed ------------------------------------------------------------------------------------------------

# Common seabed names -> rows of configs/sediments.yaml. The mapping is ours; each row carries its own source and
# status (read them with `seabed_parameters`). A name with no sourced row would map to None and be refused (none now:
# moraine, chalk and limestone were refused until sonar-z25q added Jensen et al. (2011) Table 1.3).
SEABED_CATALOGUE = {
    "clay": "clay",
    "silt": "medium_silt",
    "sand": "medium_sand",
    "gravel": "sandy_gravel",                     # the coarsest gravel class of the APL grain-size table
    "pebbles": "pebbles",
    "rock": "rock",
    "basalt": "crust1_oceanic_basalt",            # CRUST1.0 layer 6, oceanic (basaltic) upper crust
    "granite": "crust1_continental_basement",     # CRUST1.0 layer 6, continental upper crystalline crust: "granite" is ours
    "vacuum": "vacuum",                           # ideal boundaries (sonar-zbnm): R = -1, +1 exactly
    "rigid": "rigid",
    "moraine": "jensen_2011_moraine",             # Jensen et al. (2011) Table 1.3 (sonar-z25q): elastic rows
    "chalk": "jensen_2011_chalk",
    "limestone": "jensen_2011_limestone",
}
_NO_ROW = ("no row of configs/sediments.yaml gives sourced geoacoustic values for {name!r} (the open sources read so far print "
           "none for it); give the bottom as numbers ({{speed, density, attenuation}}) with their source, or add a row with its source")


def seabed(name: str) -> str:
    """The `bottom` value for a common seabed name (`SEABED_CATALOGUE`) or for any row name of configs/sediments.yaml."""
    from .sim import bottom as bottom_model
    row = SEABED_CATALOGUE.get(name, name)
    if row is None:
        raise KeyError(_NO_ROW.format(name=name))
    bottom_model._entry(row)                    # KeyError for an unknown row
    return row


def seabed_parameters(name: str, water_sound_speed_m_s: float = 1500.0) -> dict:
    """The geoacoustic parameters of a seabed (`seabed`) as the half-space the propagation tiers take: speed (m/s),
    density (ratio to the water), attenuation (dB per wavelength), shear speed and attenuation for an elastic row,
    plus the row's `status`, `source` and `unconfirmed_fields` as configs/sediments.yaml states them."""
    import warnings

    from .sim import bottom as bottom_model
    row = seabed(name)
    entry = bottom_model._entry(row)
    ideal = bottom_model.boundary_coefficient(row)
    if ideal is not None:                       # `vacuum`, `rigid` (sonar-zbnm): a constant coefficient, no half-space
        return {"row": row, "reflection_coefficient": ideal, "status": entry.get("status"),
                "source": " ".join(str(entry.get("source", "")).split()), "unconfirmed_fields": []}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        half = bottom_model.halfspace(row, float(water_sound_speed_m_s))
    return {"row": row, **{k: float(v) for k, v in half.items()}, "status": entry.get("status"),
            "source": " ".join(str(entry.get("source", "")).split()), "unconfirmed_fields": list(entry.get("unconfirmed_fields") or [])}


def bottom_numbers(speed_m_s: float, density_ratio: float, attenuation_db_per_wavelength: float) -> dict:
    """A bottom given as numbers ({speed, density, attenuation}: m/s, ratio to the water, dB per wavelength)."""
    return {"speed": float(speed_m_s), "density": float(density_ratio), "attenuation": float(attenuation_db_per_wavelength)}


# --- the surface -----------------------------------------------------------------------------------------------

def rough_surface(wind_speed_m_s: float, range_m, seed: int = 0, components: int = 30, significant_height_m: float | None = None):
    """Surface heights along one line (m, positive DOWN as Bellhop's altimetry; mean 0) at `range_m`: a frozen
    Pierson-Moskowitz wind sea, the `sea_surface` scene item's spectrum (`sim.scene.wave_components`), all trains
    travelling along the line (spread 0). Mean zero: before handing it to `ocean(..., altimetry=...)` as
    [[range, depth], ...] shift it down by its highest crest (Bellhop's profile starts at 0 m; `OceanEnvironment` refuses
    a surface above it)."""
    from .sim.scene import wave_components
    spec = {"wind_speed": float(wind_speed_m_s), "components": int(components), "spread_deg": 0.0}
    if significant_height_m is not None:
        spec["significant_height"] = float(significant_height_m)
    comp = wave_components({"spectrum": spec, "frozen": True}, np.random.default_rng(seed))
    x = np.asarray(range_m, dtype=float)
    up = np.sum(comp[:, 0][:, None] * np.sin(comp[:, 1][:, None] * x[None, :] + comp[:, 4][:, None]), axis=0)
    return -up


def surface_pairs(range_m, height_m) -> list:
    """[[range, height], ...] for `ocean(altimetry=...)`."""
    return [[float(r), float(h)] for r, h in zip(range_m, height_m)]


# --- the builder -----------------------------------------------------------------------------------------------

def build(name: str, *, water: dict | None = None, check: bool = True, **fields) -> dict:
    """An environment mapping under the canonical field names of `environment.FIELDS`: `water` is a fragment from
    a factory above (`munk()`, `pairs(...)`, `from_temperature_salinity(...)`, ...), `fields` any other field
    (`water_depth_m`, `bottom` (a name, `seabed(...)`, or `bottom_numbers(...)`), `wind_speed_m_s` or `sea_state`,
    `rms_wave_height_m`, `absorption`, `temperature_c`, `shipping`, `base`, ...; older spellings are accepted).
    `check`: refused with every problem `environment.problems` finds. The result is what a YAML file of the same
    fields loads to (`environment.load`)."""
    raw = {"name": str(name), **copy.deepcopy(water or {})}
    for key, value in fields.items():
        if value is not None:
            raw[key] = copy.deepcopy(value)
    env = _env.normalise(raw, f"environment {name!r}")
    if check:
        found = _env.problems([{k: v for k, v in env.items() if k != "base"}], named=True) if "base" not in env else []
        if found:
            raise _env.EnvironmentError("; ".join(f"{w}: {m}" for w, m in found))
        if "base" in env:
            _env.resolve(_env.load(dict(env)), strict=True, where=f"environment {name!r}")
    return env


def resolved(env) -> dict:
    """The environment as the simulator reads it (`environment.resolve`, strict): a name, a mapping or a `build`."""
    if isinstance(env, dict) and env.get("_resolved"):
        return dict(env)
    return _env.resolve(_env.load(env), strict=True)


def propagation_options(env, fidelity: str, sonar=None, **propagation) -> dict:
    """The `propagation` block of `fidelity` as the scenario layer fills it from this environment
    (`environment.apply_to_scenario`), with `propagation` typed beside it."""
    cfg = {"fidelity": fidelity, "propagation": dict(propagation)}
    return _env.apply_to_scenario(cfg, resolved(env), sonar)["propagation"]


def ocean(env, *, bathymetry=None, altimetry=None, ssp_interpolation: str | None = None, geoacoustics_by_range=None, **extra):
    """A `sim.bellhop.OceanEnvironment` for this environment, built from the block the eigenray tier is given
    (`propagation_options(env, "eigenray")["environment"]`), plus opt-in extras: `bathymetry` ([[range, depth], ...]),
    `altimetry` ([[range, height down], ...]), `ssp_interpolation` (linear | n2linear | pchip | spline) and
    `geoacoustics_by_range` (geoacoustics at each bathymetry point). Then `run_bellhop(ocean, ...)`, `BellhopProvider`."""
    from .sim.bellhop import OceanEnvironment
    kw = dict(propagation_options(env, "eigenray").get("environment") or {})
    if bathymetry is not None:
        kw["bathymetry"] = [[float(r), float(d)] for r, d in bathymetry]
        kw["depth"] = max(float(kw.get("depth", 0.0)), max(float(d) for _, d in bathymetry))
    if altimetry is not None:
        kw["altimetry"] = [[float(r), float(h)] for r, h in altimetry]
    if ssp_interpolation is not None:
        kw["ssp_interpolation"] = BELLHOP_SSP_OPTION.get(ssp_interpolation, ssp_interpolation)
    if geoacoustics_by_range is not None:
        kw["geoacoustics_by_range"] = geoacoustics_by_range
    kw.update(extra)
    return OceanEnvironment(**kw)


def scenario(env, scenario_name: str, overrides: dict | None = None) -> dict:
    """A shipped scenario run on this environment: the file as written (`config.load_scenario_config(..., expand=False)`),
    its `environment` REPLACED by this one (not merged with it), `overrides` merged, then expanded as the YAML path
    expands it (`environment.expand_scenario`). A value the scenario types against the new site is reported there."""
    from .config import deep_merge, load_scenario_config
    cfg = load_scenario_config(scenario_name, expand=False)
    cfg["environment"] = copy.deepcopy(env)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return _env.expand_scenario(cfg)
