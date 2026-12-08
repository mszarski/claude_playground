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
Medwin 1975 or Del Grosso 1974), `by_range` (a matrix over depth and range) and `stacked_casts` (casts at different ranges, put on one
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
- UNESCO / Chen-Millero (1977): NOT here. Its 41 coefficients are not printed in Jackson and Richardson (p. 459 names
  them), no open copy was readable from this machine (2026-12-08); not transcribed from memory. Listed as missing in
  docs/tasks/ENVIRONMENT_NOISE_VIZ.md.
- Seabed catalogue: every value is the tree's own row of configs/sediments.yaml with that row's source and status;
  the mapping of a common name to a row is ours (`SEABED_CATALOGUE`).
- Rough surface from wind: `sim.scene.wave_components` (a Pierson-Moskowitz spectrum sampled in wave trains; the
  `sea_surface` scene item), frozen and cut along one line.
"""

from __future__ import annotations

import copy

import numpy as np

from . import environment as _env

# --- the water ------------------------------------------------------------------------------------------------

SOUND_SPEED_FORMULAS = ("mackenzie", "teos10_poly", "medwin", "del_grosso")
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


def sound_speed(temperature_c, salinity_psu=35.0, depth_m=0.0, formula: str = "mackenzie", lat_deg: float = 30.0,
                del_grosso_pressure: str = "gauge"):
    """Sound speed (m/s) by a named formula: `mackenzie` (acoustics.sound_speed), `teos10_poly`
    (environment_feeds.seawater_sound_speed), `medwin` or `del_grosso` (depth -> sea pressure by Saunders 1981 at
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
    if formula not in SOUND_SPEED_FORMULAS:
        raise ValueError(f"formula {formula!r}: one of {', '.join(SOUND_SPEED_FORMULAS)} (UNESCO/Chen-Millero is not in the tree: "
                         "its coefficients were not read)")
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
# status (read them with `seabed_parameters`). Names with no sourced row in the tree map to None and are refused.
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
    "moraine": None,
    "chalk": None,
    "limestone": None,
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
