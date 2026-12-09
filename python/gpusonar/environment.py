"""The site a sonar works in, described once: water depth, bottom, surface state, sound speed, water
properties, absorption model and ambient-noise inputs.

ONE schema (`FIELDS`) serves the two layers that need a site:

- a scenario (`environment:` in configs/scenarios/*.yaml): inline, or the name of an environment (a file under
  configs/environments/, or an entry of a list file there or under configs/builds/environments/), or
  `{base: <name>, ...}` to change some fields of a named one. `apply_to_scenario` then gives the site's values to
  everything that needs them: `propagation` (image-source boundaries, the Bellhop ocean and its frequency),
  `time_spread`, each `reverberation` item, `receiver.ambient_noise` and `absorption`;
- a build spec (`environments:` in configs/builds/*.yaml; planner in gpusonar/depthplan.py), a list of the same
  mappings with the planning fields (`own_depth_limits_m`, `bottom_clearance_m`).

This is the SIMULATED site: the truth the synthetic sound is made in. It is not what a running sonar knows about
the water. That is the live chain's business (libs/live/environment.hpp: the sound-speed ladder a processor
climbs from a nominal value to a measured profile) and nothing here feeds it, except the two numbers a record
has always carried (`sound_speed`, and `water_depth` unless `water_depth_known: false`), and since sonar-iiql the local
sound-speed profile (`profile_depth`, `profile_speed`) unless `profile_known: false`.

Field names carry their unit (`water_depth_m`). The scenario layer's older spellings (`water_depth`, `sound_speed`,
`temperature`, `salinity`, `wind_speed`, `depth`) are accepted as aliases of the same fields (`ALIASES`); giving a
field under both spellings with different values is an error.

A value typed where the environment already gives it (a `wind_speed` in a reverberation item, a `frequency` in
`propagation`) is checked: equal is fine, different is an error unless the scenario names it under
`environment_overrides` with its reason:

    environment_overrides:
      propagation.wind_speed: "the eigenrays reflect from a flat surface; roughness is carried by time_spread"

Inside an environment, `overrides: {sound_speed_m_s: "..."}` does the same for fields of one environment that
do not agree with each other (a typed sound speed beside a temperature and salinity that imply another).
"""

from __future__ import annotations

import copy
import warnings

import numpy as np

from . import acoustics
from .acoustics import NOMINAL_SOUND_SPEED
from .config import config_dirs, load_yaml

# The water the formulas assume when an environment does not say (absorption, sound speed from temperature).
# One definition; `resolve` records which were used (`defaulted`).
DEFAULT_TEMPERATURE_C = 10.0
DEFAULT_SALINITY_PSU = 35.0
DEFAULT_REFERENCE_DEPTH_M = 0.0
DEFAULT_PH = 8.0
# The ambient-noise inputs used when a Wenz spectrum is asked for and the environment gives none.
DEFAULT_WIND_SPEED_M_S = 5.0
DEFAULT_SHIPPING = 0.5
DEFAULT_ABSORPTION = "francois_garrison"
SOUND_SPEED_TOLERANCE_M_S = 1.0         # a typed speed this far from the one its temperature implies is reported

# field -> (kind, unit, required, meaning, where to find it, what to do if unknown)
FIELDS = {
    "name": ("str", "", True, "short name (letters, digits, underscores)", "", "must be given"),
    "title": ("str", "", False, "one line for headings", "", "the name"),
    "water_depth_m": ("num", "m", False, "water depth. Left out or null: no bottom return at all (deep water, or a bottom that returns nothing): the surface image only", "chart / echo sounder", "leave it out: the non-ducting case"),
    "bottom": ("str or map", "", False, "the sea bed: a name in configs/sediments.yaml, or {speed m/s, density re water, attenuation dB/wavelength}. Needs water_depth_m", "site survey", "leave it out with water_depth_m: the bottom then only limits own depth"),
    "wind_speed_m_s": ("num", "m/s", False, "wind at 10 m: ambient noise, the wind law for the surface's rms height (when rms_wave_height_m is not given) and the bubble law", "forecast / trial plan", "5 (the link budget's)"),
    "sea_state": ("int", "", False, "0 to 9, in place of wind_speed_m_s: its median wind speed (acoustics.SEA_STATE_WIND_SPEED)", "forecast", "give wind_speed_m_s"),
    "rms_wave_height_m": ("num", "m", False, "rms displacement of the surface (a quarter of the significant wave height). An input of its own: measured heights did not follow the wind law (PHYSICS_NOTES Sec. 21)",
                          "wave buoy / forecast: significant height / 4", "leave it out: the Pierson-Moskowitz height for the wind speed"),
    "bubble_model": ("str", "", False, "wind law for the loss at each surface bounce: apl_1994 (sim/surface.py), or null for none", "", "null: no bubble loss"),
    "sound_speed_m_s": ("num", "m/s", False, "sound speed of isovelocity water", "CTD", "1500"),
    "profile": ("map", "", False, "{depth_m: [...], speed_m_s: [...]}: a sound-speed profile. The factor then comes from Bellhop (GPUSONAR_BELLHOP) and needs water_depth_m", "SVP cast / climatology", "leave it out: isovelocity"),
    "profiles_by_range": ("list of maps", "", False, "[{range_m, depth_m: [...], speed_m_s: [...]}, ...] in place of `profile`: water that changes with horizontal distance from the sonar, the same on every "
                          "bearing (Bellhop's 2-D sound-speed field). The first is at range_m 0: the LOCAL profile, the one the vehicle measures; ranges increase; every profile is on the same "
                          "depth grid, from 0 to the bottom or deeper. Linear in range between two profiles; the last holds beyond its range", "SVP casts along the line / an ocean model", "leave it out: the same water everywhere"),
    "temperature_c": ("num", "deg C", False, "water temperature: absorption, and the sound speed when none is given", "CTD", "10 for absorption (flagged in `defaulted`)"),
    "salinity_psu": ("num", "PSU", False, "salinity: absorption, sound speed; under 5 is fresh water", "CTD", "35"),
    "ph": ("num", "", False, "acidity, for the boric-acid term of absorption", "climatology", "8"),
    "reference_depth_m": ("num", "m", False, "depth at which absorption and the sound-speed formula are evaluated", "the sonar's working depth", "0"),
    "absorption": ("str", "", False, "absorption model: francois_garrison, ainslie_mccolm, thorp or none", "", "francois_garrison"),
    "shipping": ("num", "", False, "shipping activity for the ambient-noise spectrum, 0 (light) to 1 (heavy)", "site knowledge", "0.5"),
    "water_depth_known": ("bool", "", False, "false: the simulated vehicle is not told the water depth (the record's environment.water_depth stays unset; a processor has it from navigation or not at all)", "", "true"),
    "profile_known": ("bool", "", False, "false: the simulated vehicle did not measure the sound-speed profile (the record carries none, so the live chain maps echo time to range "
                      "with the record's one speed: the bias case; sonar-iiql). Left out: a scenario with a `profile` writes it (the local one) into every record", "", "true"),
    "frame_origin_lla": ("[lat, lon, alt]", "deg, deg, m", False, "where the local frame's origin is on the globe (written into records)", "survey plan", "leave it out"),
    "own_depth_limits_m": ("[shallowest, deepest]", "m", False, "depths the platform may operate at in this water (a static frame: depths it can be hung at); never deeper than the build's platform.max_depth_m", "the operating rules",
                           "5 m to the build's platform.max_depth_m (300 m when that is not given: a placeholder, flagged)"),
    "bottom_clearance_m": ("num", "m", False, "how close to the bottom the platform may come", "operating rules", "10: a placeholder, flagged"),
    "bottom_scattering": ("map or false", "", False, "the sea bed's scattering for reverberation, in the form of a scenario's `reverberation:` item without its boundary: {model: lambert, mu_db: -27.0}, "
                          "{model: fluid_sediment, sediment: <name>}, {sediment: rock}, {model: searay_bottom, bottom_type: sand}; false: the site's bottom does not scatter. Left out: derived from "
                          "`bottom` by `boundary_scattering` (a sediment name: its fluid-sediment row at 10-100 kHz, else its Lambert parameter)", "backscatter measurement at the site",
                          "derived from `bottom`; where it cannot be, reverberation from the bottom is NOT INCLUDED and every output says why"),
    "surface_scattering": ("map or false", "", False, "the sea surface's scattering for reverberation, as `bottom_scattering`: {model: chapman_harris}, {model: bubble_layer_surface}, ...; the wind is "
                           "the site's (`wind_speed_m_s`). false: none. Left out: Chapman-Harris at the site's wind (`boundary_scattering`)", "",
                           "Chapman-Harris at the site's wind; without a wind, reverberation from the surface is NOT INCLUDED and every output says why"),
    "reverberation_k_shape": ("num", "", False, "K-distribution shape parameter nu (> 0) for spatially correlated reverberation clutter texture (Abraham and Lyons 2002; left out or null: Rayleigh, nu = inf)",
                              "reverberation tail fit at the site", "leave it out: Rayleigh reverberation (nu = inf)"),
    "reverberation_correlation_length_m": ("num or [Lx, Ly]", "m", False, "horizontal world-frame correlation length (m) of K-distributed reverberation clutter patches",
                                           "seabed / wave spatial scale", "leave it out: twice the mid-window resolution cell (at least 5 m seabed, 15 m surface)"),
    "illustrative": ("bool", "", False, "true: nobody measured this environment; it is an example", "", "true"),
    "note": ("str", "", False, "where the values come from, in words", "", "leave it out"),
    "overrides": ("map", "", False, "{field: reason}: fields of this environment stated on purpose although another field implies a different value (a nominal sound speed beside a temperature)", "", "leave it out"),
    "base": ("str", "", False, "the named environment this one changes (scenario layer)", "", "leave it out"),
}
# What a scenario may say beyond the table's words (docs/CONFIGURATION.md, "Environment"): `name` is optional inline;
# `sound_speed_m_s` left out is the profile (the local one of `profiles_by_range`) at reference_depth_m, else Mackenzie/Marczak from temperature_c and
# salinity_psu, else acoustics.NOMINAL_SOUND_SPEED, and beside a profile it is the speed at the sonar (what a record
# carries); `profile` may be a named family: {family: munk[, axis_depth_m, axis_speed_m_s, points]} or
# {family: linear, surface_speed_m_s, gradient_per_s}.
# The fields the depth planner reads (the build layer's guide lists these; gpusonar.depthplan.ENVIRONMENT_FIELDS).
PLANNING_FIELDS = ("name", "title", "water_depth_m", "bottom", "wind_speed_m_s", "sea_state", "rms_wave_height_m", "bubble_model", "sound_speed_m_s",
                   "profile", "own_depth_limits_m", "bottom_clearance_m", "bottom_scattering", "surface_scattering",
                   "reverberation_k_shape", "reverberation_correlation_length_m", "illustrative", "note")
# Older spellings of the scenario layer, accepted everywhere an environment is read.
ALIASES = {"water_depth": "water_depth_m", "sound_speed": "sound_speed_m_s", "temperature": "temperature_c", "salinity": "salinity_psu",
           "wind_speed": "wind_speed_m_s", "rms_wave_height": "rms_wave_height_m", "depth": "reference_depth_m",
           "k_shape": "reverberation_k_shape"}
PROFILE_FAMILIES = ("munk", "linear")
SURFACE_REVERB_MODELS = ("chapman_harris", "kraus_surface", "bubble_layer_surface", "dahl_1999_bistatic", "bragg_capillary")
BOTTOM_REVERB_MODELS = ("lambert", "searay_bottom", "fluid_sediment")


_TOLD: set = set()


class EnvironmentError(ValueError):       # noqa: A001 (a ValueError: existing callers catch that)
    """An environment, or a scenario's use of one, that does not hold together."""


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _same(a, b) -> bool:
    """Two configured values agree (numbers to a part in 1e9, mappings and lists item by item)."""
    if _num(a) and _num(b):
        return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)), abs(float(b)))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def normalise(env: dict | None, where: str = "environment", strict: bool = True) -> dict:
    """A copy of an environment mapping under the canonical field names (`ALIASES` resolved). `strict`: unknown
    fields are an error (a scenario or a file); otherwise they pass through (a mapping built in code)."""
    out = {}
    for key, value in (env or {}).items():
        canon = ALIASES.get(key, key)
        if strict and canon not in FIELDS:
            raise EnvironmentError(f"{where}.{key}: unknown field; fields are {', '.join(FIELDS)} (older spellings: {', '.join(ALIASES)})")
        if canon in out and not _same(out[canon], value):
            raise EnvironmentError(f"{where}: {canon} is given twice ({key} and another spelling) with different values")
        out[canon] = copy.deepcopy(value)
    return out


# --- named environments -------------------------------------------------------------------------------

def _environment_files() -> list:
    out = []
    for root in config_dirs():
        for sub in (("environments",), ("builds", "environments")):
            d = root.joinpath(*sub)
            if d.is_dir():
                out += sorted(d.glob("*.yaml"))
    return out


def known() -> list:
    """Names a scenario can give: files of configs/environments/ and entries of the list files."""
    names = []
    for path in _environment_files():
        data = load_yaml(path)
        if isinstance(data.get("environments"), list):
            names += [str(e.get("name")) for e in data["environments"] if isinstance(e, dict)]
        else:
            names.append(path.stem)
    return sorted(set(names))


def load_named(name: str, _seen=()) -> dict:
    """The named environment, canonical field names, its own `base` resolved. A file configs/environments/<name>.yaml
    (one mapping) wins; else an entry of that name in a list file (`environments: [...]`) there or under
    configs/builds/environments/."""
    if name in _seen:
        raise EnvironmentError(f"environment inheritance loop at {name!r}")
    found = None
    files = _environment_files()
    for path in files:
        if path.stem == name and path.parent.name == "environments" and path.parent.parent.name != "builds":
            data = load_yaml(path)
            if not isinstance(data.get("environments"), list):
                found = dict(data)
                found.setdefault("name", name)
                break
    if found is None:
        for path in files:
            data = load_yaml(path)
            for e in data.get("environments") or [] if isinstance(data.get("environments"), list) else []:
                if isinstance(e, dict) and e.get("name") == name:
                    found = dict(e)
                    break
            if found is not None:
                break
    if found is None:
        raise FileNotFoundError(f"no environment {name!r}; known: {', '.join(known())}")
    return _with_base(normalise(found, f"environment {name!r}"), _seen + (name,))


def _with_base(env: dict, _seen=()) -> dict:
    base = env.pop("base", None)
    if base is None:
        return env
    parent = load_named(str(base), _seen)
    out = dict(parent)
    if "sea_state" in env or "wind_speed_m_s" in env:           # the two say the same thing: the child's replaces both
        out.pop("sea_state", None)
        out.pop("wind_speed_m_s", None)
    if "profile" in env and "sound_speed_m_s" not in env:
        out.pop("sound_speed_m_s", None)
    if "bottom" in env and "bottom_scattering" not in env:      # the parent's bed scattered as the parent's bed: a new bed is derived anew
        out.pop("bottom_scattering", None)
    if "profiles_by_range" in env:                               # the child's water replaces the parent's, however the parent wrote it
        if "sound_speed_m_s" not in env:
            out.pop("sound_speed_m_s", None)
        out.pop("profile", None)
    elif "profile" in env:
        out.pop("profiles_by_range", None)
    overrides = {**(parent.get("overrides") or {}), **(env.get("overrides") or {})}
    out.update(env)
    if overrides:
        out["overrides"] = overrides
    return out


def load(value, where: str = "environment") -> dict:
    """An environment as a scenario gives it (None, a name, or a mapping with an optional `base`), canonical names."""
    if value is None:
        return {}
    if isinstance(value, str):
        return load_named(value)
    if not isinstance(value, dict):
        raise EnvironmentError(f"{where}: give a mapping or the name of an environment")
    return _with_base(normalise(value, where))


def load_list(value) -> list:
    """The `environments` value of a build spec as a list: a list as written, or the named list file's entries
    (configs/builds/environments/<name>.yaml or configs/environments/<name>.yaml)."""
    if value is None:
        return []
    if isinstance(value, str):
        for path in _environment_files():
            if path.stem == value:
                data = load_yaml(path)
                if isinstance(data.get("environments"), list):
                    return list(data["environments"])
        lists = sorted({p.stem for p in _environment_files() if isinstance(load_yaml(p).get("environments"), list)})
        raise FileNotFoundError(f"no environment file {value!r}; known: {', '.join(lists)}")
    return list(value)


# --- checking -----------------------------------------------------------------------------------------

def problems(envs, named: bool = True) -> list:
    """(field, message) for everything wrong with a list of environments. `named`: each needs a unique name (a
    build spec's list); a scenario's inline environment needs none."""
    if not isinstance(envs, list):
        return [("environments", "must be a list of environments ({name, water_depth_m, bottom, wind_speed_m_s, ...}) or the name of a file under configs/builds/environments/")]
    out, seen = [], set()
    for i, e in enumerate(envs):
        where = f"environments[{i}]"
        if not isinstance(e, dict):
            out.append((where, "must be a mapping"))
            continue
        name = e.get("name")
        where = f"environments.{name}" if isinstance(name, str) else where
        canon = {}
        for key, value in e.items():
            c = ALIASES.get(key, key)
            if c not in FIELDS:
                out.append((f"{where}.{key}", f"unknown field; fields are {', '.join(FIELDS)}"))
            elif c in canon and not _same(canon[c], value):
                out.append((f"{where}.{key}", f"given twice (as {c} too) with different values"))
            canon[c] = value
        e = canon
        if named or name is not None:
            if not isinstance(name, str) or not name.replace("_", "").isalnum():
                out.append((f"{where}.name", "give the environment a name of letters, digits and underscores"))
            elif name in seen:
                out.append((f"{where}.name", "two environments have this name"))
            seen.add(name)
        depth = e.get("water_depth_m")
        if depth is not None and not (_num(depth) and depth > 0):
            out.append((f"{where}.water_depth_m", f"is {depth!r}; a depth in metres, or leave it out for no bottom return"))
            depth = None
        bottom = e.get("bottom")
        if bottom is not None:
            if depth is None:
                out.append((f"{where}.bottom", "a bottom needs water_depth_m"))
            if isinstance(bottom, str):
                from .sim import bottom as bottom_model
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        bottom_model.sediment_reflection(bottom)
                except (KeyError, ValueError) as exc:
                    out.append((f"{where}.bottom", f"{bottom!r} is not a sediment of configs/sediments.yaml ({exc})"))
            elif not (isinstance(bottom, dict) and all(_num(bottom.get(k)) for k in ("speed", "density"))):
                out.append((f"{where}.bottom", "give a sediment name of configs/sediments.yaml or {speed (m/s), density (re water), attenuation (dB/wavelength)}"))
        for side in ("bottom", "surface"):
            out += [(f"{where}.{side}_scattering", m) for m in _scattering_problems(side, e.get(f"{side}_scattering"), e)]
        if e.get("sea_state") is not None and e.get("wind_speed_m_s") is not None:
            out.append((f"{where}.sea_state", "give sea_state or wind_speed_m_s, not both"))
        if e.get("sea_state") is not None:
            try:
                acoustics.sea_state_wind_speed(e["sea_state"])
            except ValueError as exc:
                out.append((f"{where}.sea_state", str(exc)))
        for key in ("wind_speed_m_s", "rms_wave_height_m", "bottom_clearance_m", "salinity_psu", "reference_depth_m"):
            if e.get(key) is not None and not (_num(e[key]) and e[key] >= 0):
                out.append((f"{where}.{key}", f"is {e[key]!r}; a number >= 0 ({FIELDS[key][1]})"))
        if e.get("rms_wave_height_m") is not None and _num(e["rms_wave_height_m"]) and e["rms_wave_height_m"] > 5.0:
            out.append((f"{where}.rms_wave_height_m", f"{e['rms_wave_height_m']} m rms is a significant height of {4 * e['rms_wave_height_m']:g} m: is this the significant height? The field is the rms displacement (a quarter of it)"))
        if e.get("bubble_model") is not None:
            from .sim import surface as surface_model
            if e["bubble_model"] not in surface_model.BUBBLE_LOSS_MODELS:
                out.append((f"{where}.bubble_model", f"{e['bubble_model']!r}: one of {', '.join(sorted(surface_model.BUBBLE_LOSS_MODELS))}, or null"))
        lim = e.get("own_depth_limits_m")
        if lim is not None and not (isinstance(lim, list) and len(lim) == 2 and all(_num(x) for x in lim) and 0 < lim[0] < lim[1]):
            out.append((f"{where}.own_depth_limits_m", f"is {lim!r}; give [shallowest, deepest] in metres"))
        elif lim is not None and depth is not None and lim[0] >= depth:
            out.append((f"{where}.own_depth_limits_m", f"the shallowest operating depth ({lim[0]:g} m) is below the bottom ({depth:g} m)"))
        prof = e.get("profile")
        if prof is not None:
            if isinstance(prof, dict) and prof.get("family") is not None:
                if prof["family"] not in PROFILE_FAMILIES:
                    out.append((f"{where}.profile", f"family {prof['family']!r}: one of {', '.join(PROFILE_FAMILIES)}"))
                elif prof["family"] == "linear" and not all(_num(prof.get(k)) for k in ("surface_speed_m_s", "gradient_per_s")):
                    out.append((f"{where}.profile", "a linear profile needs surface_speed_m_s and gradient_per_s"))
            else:
                ok = isinstance(prof, dict) and isinstance(prof.get("depth_m"), list) and isinstance(prof.get("speed_m_s"), list) and len(prof["depth_m"]) == len(prof["speed_m_s"]) >= 2
                if not ok or any(b <= a for a, b in zip(prof["depth_m"], prof["depth_m"][1:])):
                    out.append((f"{where}.profile", "give {depth_m: [...], speed_m_s: [...]} of equal length, depths increasing, or {family: munk | linear, ...}"))
            if depth is None:
                out.append((f"{where}.profile", "a sound-speed profile needs water_depth_m (Bellhop needs a bottom)"))
        if e.get("profiles_by_range") is not None:
            out += [(f"{where}.profiles_by_range", m) for m in _profiles_by_range_problems(e["profiles_by_range"], depth, prof is not None)]
        for key in ("sound_speed_m_s", "temperature_c", "ph", "shipping"):
            if e.get(key) is not None and not _num(e[key]):
                out.append((f"{where}.{key}", f"is {e[key]!r}; a number"))
        if e.get("sound_speed_m_s") is not None and _num(e["sound_speed_m_s"]) and not 1300.0 <= e["sound_speed_m_s"] <= 1700.0:
            out.append((f"{where}.sound_speed_m_s", f"{e['sound_speed_m_s']} m/s is not a speed of sound in water (1300 to 1700)"))
        if e.get("reverberation_k_shape") is not None:
            ks = e["reverberation_k_shape"]
            if not (_num(ks) and not np.isnan(float(ks)) and float(ks) > 0.0):
                out.append((f"{where}.reverberation_k_shape", f"is {ks!r}; a positive number (> 0), or null for Rayleigh"))
        if e.get("reverberation_correlation_length_m") is not None:
            cl = e["reverberation_correlation_length_m"]
            ok_cl = (_num(cl) and np.isfinite(float(cl)) and float(cl) > 0.0) or (
                isinstance(cl, (list, tuple)) and len(cl) == 2 and all(_num(x) and np.isfinite(float(x)) and float(x) > 0.0 for x in cl)
            )
            if not ok_cl:
                out.append((f"{where}.reverberation_correlation_length_m", f"is {cl!r}; a positive number or [Lx, Ly] in metres"))
        if e.get("absorption") is not None and e["absorption"] not in (*acoustics._MODELS, "none"):
            out.append((f"{where}.absorption", f"{e['absorption']!r}: one of {', '.join(acoustics._MODELS)}, none"))
        if e.get("overrides") is not None and not (isinstance(e["overrides"], dict) and all(k in FIELDS for k in e["overrides"])):
            out.append((f"{where}.overrides", "a mapping {field: reason} of this environment's own fields"))
    return out


def _scattering_problems(side: str, value, env: dict) -> list:
    """What is wrong with a `bottom_scattering` / `surface_scattering` value (messages; empty: nothing)."""
    if value is None or value is False:
        return []
    models = BOTTOM_REVERB_MODELS if side == "bottom" else SURFACE_REVERB_MODELS
    if not isinstance(value, dict):
        return [f"give a mapping in the form of a `reverberation:` item ({{model: {models[0]}, ...}}) or false; got {value!r}"]
    out = []
    model = value.get("model", "lambert" if side == "bottom" else None)
    if model not in models:
        out.append(f"model {model!r}: on the {side}, one of {', '.join(models)}")
    banned = sorted({"boundary", "boundary_z", "bathymetry"} & set(value)) + (["wind_speed"] if side == "surface" and "wind_speed" in value else [])
    if banned:
        out.append(f"{', '.join(banned)}: the site gives {'the wind' if banned == ['wind_speed'] else 'where its boundaries are'}; leave them out")
    if side == "bottom" and model == "lambert" and "mu_db" not in value and "sediment" not in value:
        out.append("a Lambert bottom needs mu_db (dB) or a sediment with a Lambert parameter (rock, pebbles): there is no default strength")
    if side == "bottom" and env.get("bottom") is None:
        out.append("bottom scattering needs the site's bottom and water_depth_m")
    if value.get("k_shape") is not None and not (_num(value["k_shape"]) and not np.isnan(float(value["k_shape"])) and float(value["k_shape"]) > 0.0):
        out.append(f"k_shape: is {value['k_shape']!r}; a positive number (> 0), or null for Rayleigh")
    return out


def _profiles_by_range_problems(sections, depth, beside_profile: bool) -> list:
    """What is wrong with a `profiles_by_range` value (messages; empty: nothing)."""
    form = "give [{range_m, depth_m: [...], speed_m_s: [...]}, ...]: two profiles or more, the first at range_m 0, ranges increasing, all on one depth grid"
    if beside_profile:
        return ["give `profile` (the same water everywhere) or `profiles_by_range` (water that changes with range), not both"]
    if not (isinstance(sections, list) and len(sections) >= 2 and all(isinstance(s, dict) for s in sections)):
        return [form]
    out = []
    for i, s in enumerate(sections):
        extra = sorted(set(s) - {"range_m", "depth_m", "speed_m_s"})
        if extra:
            out.append(f"profile {i}: unknown keys {extra} (range_m, depth_m, speed_m_s)")
        z, c = s.get("depth_m"), s.get("speed_m_s")
        if not (_num(s.get("range_m")) and isinstance(z, list) and isinstance(c, list) and len(z) >= 2 and all(_num(v) for v in z) and all(_num(v) for v in c)):
            out.append(f"profile {i}: {form}")
        elif len(z) != len(c):
            out.append(f"profile {i}: {len(z)} depths and {len(c)} speeds")
        elif any(not 1300.0 <= v <= 1700.0 for v in c):
            out.append(f"profile {i}: a speed outside 1300 to 1700 m/s is not a speed of sound in water")
    if out:
        return out
    ranges = [float(s["range_m"]) for s in sections]
    grid = sections[0]["depth_m"]
    if ranges[0] != 0.0:
        out.append(f"the first profile is at range_m {ranges[0]:g}; it must be at 0: the local profile, the water at the sonar (nothing is extended towards the sonar)")
    if any(b <= a for a, b in zip(ranges, ranges[1:])):
        out.append(f"ranges must increase; they are {ranges}")
    if grid[0] != 0 or any(b <= a for a, b in zip(grid, grid[1:])):
        out.append("depth_m must start at 0 (the surface) and increase")
    for i, s in enumerate(sections[1:], 1):
        if not _same(s["depth_m"], grid):
            out.append(f"profile {i} (range_m {ranges[i]:g}) is on another depth grid than profile 0: all profiles must give their speeds at the same depths (Bellhop's 2-D field has one grid)")
    if depth is None:
        out.append("sound-speed profiles need water_depth_m (Bellhop needs a bottom)")
    elif grid[-1] < depth - 1e-9:
        out.append(f"the profiles end at {grid[-1]:g} m and water_depth_m is {depth:g}: they must reach the bottom (nothing is extended)")
    return out


# --- derived quantities -------------------------------------------------------------------------------

def profile_sections(env: dict):
    """(range [m], depth [m], speed [n_range][n_depth] m/s) of an environment whose water changes with range
    (`profiles_by_range`), or None."""
    sections = env.get("profiles_by_range")
    if sections is None:
        return None
    return ([float(s["range_m"]) for s in sections], [float(v) for v in sections[0]["depth_m"]],
            [[float(v) for v in s["speed_m_s"]] for s in sections])


def profile_arrays(env: dict):
    """(depth [m], speed [m/s]) of the environment's sound-speed profile, or None for isovelocity water. A named
    family is sampled down to the water depth. In water that changes with range (`profiles_by_range`) this is the
    LOCAL profile: the one at the sonar, the first of the list."""
    if env.get("profile") is None and env.get("profiles_by_range") is not None:
        _, z, c = profile_sections(env)
        return z, c[0]
    prof = env.get("profile")
    if prof is None:
        return None
    if prof.get("family") is None:
        return [float(v) for v in prof["depth_m"]], [float(v) for v in prof["speed_m_s"]]
    depth = env.get("water_depth_m")
    if depth is None:
        raise EnvironmentError("environment.profile: a named family needs water_depth_m")
    if prof["family"] == "munk":
        from .sim.bellhop import munk_profile
        z, c = munk_profile(float(depth), int(prof.get("points", 51)), float(prof.get("axis_depth_m", 1300.0)), float(prof.get("axis_speed_m_s", NOMINAL_SOUND_SPEED)))
        return [float(v) for v in z], [float(v) for v in c]
    if prof["family"] == "linear":
        c0, g = float(prof["surface_speed_m_s"]), float(prof["gradient_per_s"])
        return [0.0, float(depth)], [c0, c0 + g * float(depth)]
    raise EnvironmentError(f"environment.profile: unknown family {prof['family']!r}")


def wind_speed(env: dict, default: float | None = None):
    """Wind speed (m/s) of an environment under either layer's field names: `sea_state` means its median wind."""
    if env.get("sea_state") is not None:
        return float(acoustics.sea_state_wind_speed(env["sea_state"]))
    for key in ("wind_speed_m_s", "wind_speed"):
        if env.get(key) is not None:
            return float(env[key])
    return default


def coverage_site(env: dict, where: str = "environment") -> dict:
    """What the live chain's coverage picture (`chain.coverage`; gpusonar.coverage.of_build) takes from a site:
    {water_depth_m, bottom, wind_speed_m_s}. Nothing is defaulted: a site that does not state its water depth, its bottom
    or its wind (`wind_speed_m_s` or `sea_state`) is refused, by name. `bottom` comes back as the chain takes it:
    {sediment: name} or {speed, density, attenuation}."""
    env = normalise(env, where, strict=False)
    wind = wind_speed(env)
    missing = [key for key, value in (("water_depth_m", env.get("water_depth_m")), ("bottom", env.get("bottom")), ("wind_speed_m_s (or sea_state)", wind)) if value is None]
    if missing:
        raise EnvironmentError(f"{where}: the coverage picture needs the site's water depth, bottom and wind, and this environment does not give {', '.join(missing)}. "
                               "They are facts of the site and have no default: without the water depth and the bottom the picture is the deep-water one, in which nothing returns "
                               "from the bottom, and it says that targets the chain detects cannot be seen")
    if not _num(env["water_depth_m"]) or float(env["water_depth_m"]) <= 0.0:
        raise EnvironmentError(f"{where}.water_depth_m: {env['water_depth_m']!r}; a positive number of metres")
    bottom = {"sediment": env["bottom"]} if isinstance(env["bottom"], str) else {k: float(v) for k, v in dict(env["bottom"]).items()}
    return {"water_depth_m": float(env["water_depth_m"]), "bottom": bottom, "wind_speed_m_s": float(wind)}


# --- the boundaries' scattering: ONE rule for the simulator, the link budget and the coverage picture --------------------
# Sources (status words of docs/REFERENCES.md):
# - the fluid-sediment model (sim/bottom.py) holds 10-100 kHz: Williams and Jackson (1998) pp. 169-170, confirmed
#   (docs/references/bottom_bistatic_williams_jackson_1998.md); Jackson and Briggs (1992), confirmed (its note, Sec. 2).
# - Chapman-Harris was fitted at 400-6400 Hz with winds to 15 m/s: McDaniel (1993) eq. (27) and its stated range,
#   confirmed (docs/references/CONFORMANCE.md, the Chapman-Harris rows). Every shipped scenario with a surface item uses
#   it, at every band (4 to 345 kHz); outside the fit it is an extrapolation (CONFORMANCE A13), said here by a warning.
# - The Lambert parameters of `rock` and `pebbles` are the table's (configs/sediments.yaml, D-88).
# The rule itself (which source applies when) is ours.
FLUID_SEDIMENT_BAND_HZ = (10.0e3, 100.0e3)
CHAPMAN_HARRIS_BAND_HZ = (400.0, 6400.0)
CHAPMAN_HARRIS_MAX_WIND_M_S = 15.0
_SCATTER_TOLD: set = set()

# Tiers whose paths run in one sound speed (the environment's: the speed at the sonar); a depth profile does not act
# there (sonar-kvjc, finding 1). `refracted`, `eigenray` and `eigenray3d` trace through it.
ONE_SPEED_TIERS = ("free_field", "image_source", "sediment")


def boundary_scattering(env: dict, frequency: float, where: str = "environment") -> dict:
    """The boundaries' scattering of a site at `frequency` (Hz, the band centre), by one rule:

    bottom   `bottom_scattering` when the environment states it (false: none); else from `bottom`: a sediment name whose
             row of configs/sediments.yaml is a complete fluid sediment, at 10-100 kHz -> {model: fluid_sediment,
             sediment: name}; a row with a Lambert parameter (rock, pebbles) -> {sediment: name}, Lambert's law at it;
             anything else (a bottom given as numbers, a reflection-only row, a fluid sediment outside 10-100 kHz) ->
             NOT INCLUDED, with the reason. Never a default strength.
    surface  `surface_scattering` when stated (false: none), at the site's wind; else Chapman-Harris at the site's wind
             (`wind_speed_m_s` or `sea_state`), with a warning outside its fitted 0.4-6.4 kHz or above 15 m/s; no wind ->
             NOT INCLUDED, with the reason.

    Returns {items: the scenario's `reverberation:` items (each with `boundary`), notes: {bottom, surface}: None when
    included, else "not included: <reason>", sources: {bottom, surface}: how each was had, in words}. `env`: an environment
    under either spelling, or a resolved one (gpusonar.environment.resolve)."""
    e = normalise(env, where, strict=False)
    fc = float(frequency)
    items, notes, sources = [], {"bottom": None, "surface": None}, {"bottom": None, "surface": None}
    depth = e.get("water_depth_m", e.get("site_water_depth"))
    bottom, stated = e.get("bottom"), e.get("bottom_scattering")
    if stated is False:
        notes["bottom"] = "not included: the environment states that its bottom does not scatter (bottom_scattering: false)"
    elif bottom is None or depth is None:
        notes["bottom"] = "not included: the environment states no bottom" + ("" if depth is not None else " (no water_depth_m)")
    elif stated is not None:
        items.append({**copy.deepcopy(stated), "boundary": "bottom"})
        sources["bottom"] = "stated (bottom_scattering)"
    elif isinstance(bottom, str):
        from .sim import bottom as bottom_model
        entry = bottom_model._entry(bottom)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")             # the row's status is said where it is used (the simulator's loader)
                bottom_model.sediment(bottom)
            complete = True
        except ValueError:
            complete = False
        if complete and FLUID_SEDIMENT_BAND_HZ[0] <= fc <= FLUID_SEDIMENT_BAND_HZ[1]:
            items.append({"model": "fluid_sediment", "sediment": bottom, "boundary": "bottom"})
            sources["bottom"] = f"derived: the fluid-sediment model of {bottom!r} (configs/sediments.yaml)"
        elif "empirical_backscatter" in entry:
            items.append({"sediment": bottom, "boundary": "bottom"})
            sources["bottom"] = f"derived: Lambert's law at {bottom!r}'s parameter (configs/sediments.yaml)"
        elif complete:
            notes["bottom"] = (f"not included: the fluid-sediment model of {bottom!r} holds 10-100 kHz (Williams and Jackson 1998) and the band centre is "
                               f"{fc / 1e3:.3g} kHz; state bottom_scattering")
        else:
            notes["bottom"] = f"not included: {bottom!r} has no scattering parameters in configs/sediments.yaml (reflection only); state bottom_scattering"
    else:
        notes["bottom"] = ("not included: the bottom is given as numbers (speed, density, attenuation), from which no scattering strength follows; "
                           "name a sediment of configs/sediments.yaml or state bottom_scattering")
    stated, wind = e.get("surface_scattering"), wind_speed(e)
    if stated is False:
        notes["surface"] = "not included: the environment states that its surface does not scatter (surface_scattering: false)"
    elif wind is None:
        notes["surface"] = "not included: the environment states no wind (wind_speed_m_s or sea_state)"
    else:
        item = {"model": "chapman_harris"} if stated is None else copy.deepcopy(stated)
        items.append({**item, "wind_speed": float(wind), "boundary": "surface"})
        sources["surface"] = ("stated (surface_scattering)" if stated is not None else "derived: Chapman-Harris") + f" at the wind of the site, {float(wind):g} m/s"
        if item.get("model") == "chapman_harris":
            outside = [w for w, bad in ((f"{fc / 1e3:.3g} kHz is outside its fitted 0.4-6.4 kHz", not CHAPMAN_HARRIS_BAND_HZ[0] <= fc <= CHAPMAN_HARRIS_BAND_HZ[1]),
                                        (f"{float(wind):g} m/s is above its 15 m/s", float(wind) > CHAPMAN_HARRIS_MAX_WIND_M_S)) if bad]
            if outside:
                sources["surface"] += " (an extrapolation: " + "; ".join(outside) + ")"
                key = (round(fc), round(float(wind), 3))
                if key not in _SCATTER_TOLD:
                    _SCATTER_TOLD.add(key)
                    warnings.warn(f"{where}: surface reverberation by Chapman-Harris, an extrapolation: {'; '.join(outside)} (McDaniel 1993; "
                                  "docs/references/CONFORMANCE.md, A13)", stacklevel=2)
    return {"items": items, "notes": notes, "sources": sources}


def scattering_note(found: dict) -> str:
    """One line for an output from `boundary_scattering`'s result: what is included and how, what is not and why."""
    parts = []
    for side in ("bottom", "surface"):
        parts.append(f"{side}: {found['notes'][side] if found['notes'][side] else 'included, ' + found['sources'][side]}")
    return "; ".join(parts)


def resolve(env, depth: float = 0.0, strict: bool = False, where: str = "environment") -> dict:
    """The environment the simulator works with, from what a scenario or a caller gave (a name, a mapping under
    either spelling, or an already resolved mapping): the keys the simulator has always used (`sound_speed`, and
    `temperature`, `salinity`, `depth`, `ph`, `water_depth`, `frame_origin_lla` when given) plus the site
    (`site_water_depth`, `wind_speed`, `rms_wave_height`, `bottom`, `profile`, `bubble_model`, `absorption`, `shipping`, `name`), and
    `defaulted`: the names of the values nobody gave. Water that changes with range (`profiles_by_range`): `profile`
    is the local profile (range 0) and `profile_by_range` = {range, speed} holds all of them on its depth grid.

    Sound speed: the one given; else the profile (the local one) at the reference depth; else Mackenzie/Marczak from the temperature,
    salinity and reference depth (or `depth`, the caller's); else `acoustics.NOMINAL_SOUND_SPEED`."""
    if isinstance(env, dict) and env.get("_resolved"):
        return dict(env)
    e = load(env, where) if strict or isinstance(env, str) else _with_base(normalise(env, where, strict=False))
    if strict:
        found = problems([e], named=False)
        if found:
            raise EnvironmentError("; ".join(f"{w.replace('environments[0]', where).replace('environments.', where + ' ')}: {m}" for w, m in found))
    out = {k: v for k, v in e.items() if k not in FIELDS}             # a caller's own keys pass through (not strict)
    defaulted = []
    legacy = {"temperature_c": "temperature", "salinity_psu": "salinity", "reference_depth_m": "depth", "ph": "ph",
              "water_depth_m": "water_depth", "frame_origin_lla": "frame_origin_lla", "rms_wave_height_m": "rms_wave_height",
              "bottom": "bottom", "bubble_model": "bubble_model", "absorption": "absorption", "shipping": "shipping", "name": "name",
              "bottom_scattering": "bottom_scattering", "surface_scattering": "surface_scattering",
              "reverberation_k_shape": "reverberation_k_shape",
              "reverberation_correlation_length_m": "reverberation_correlation_length_m"}
    for canon, key in legacy.items():
        if e.get(canon) is not None:
            out[key] = copy.deepcopy(e[canon])
    wind = wind_speed(e)
    if wind is not None:
        out["wind_speed"] = wind
    prof = profile_arrays(e)
    if prof is not None:
        out["profile"] = {"depth": prof[0], "speed": prof[1]}
        if e.get("profile_known") is False:
            out["profile_known"] = False      # sonar-iiql: the record carries no profile (sonar.make_record)
    sections = profile_sections(e)
    if sections is not None:
        out["profile_by_range"] = {"range": sections[0], "speed": sections[2]}
    if e.get("water_depth_m") is not None:
        # `water_depth` is what the simulated vehicle is told (a record carries it; processors read it); the site's own
        # depth, which propagation and reverberation use, is `site_water_depth`. They differ only when
        # `water_depth_known: false`.
        out["site_water_depth"] = out["water_depth"]
        if e.get("water_depth_known") is False:
            del out["water_depth"]
    overrides = e.get("overrides") or {}
    c = e.get("sound_speed_m_s")
    if c is None:
        if prof is not None:
            c = float(np.interp(float(e.get("reference_depth_m", DEFAULT_REFERENCE_DEPTH_M)), prof[0], prof[1]))
        elif e.get("temperature_c") is not None:
            c = acoustics.sound_speed(e["temperature_c"], e.get("salinity_psu", DEFAULT_SALINITY_PSU), e.get("reference_depth_m", depth))
        else:
            c = NOMINAL_SOUND_SPEED
            defaulted.append("sound_speed")
    elif strict:
        if e.get("temperature_c") is not None and prof is None:
            implied = acoustics.sound_speed(e["temperature_c"], e.get("salinity_psu", DEFAULT_SALINITY_PSU), e.get("reference_depth_m", depth))
            seen = (float(c), float(e["temperature_c"]), float(e.get("salinity_psu", DEFAULT_SALINITY_PSU)))
            if abs(float(c) - implied) > SOUND_SPEED_TOLERANCE_M_S and "sound_speed_m_s" not in overrides and seen not in _TOLD:
                _TOLD.add(seen)                        # once per process for one water
                warnings.warn(f"{where}: sound_speed_m_s {float(c):g} beside temperature_c {e['temperature_c']:g} and salinity_psu "
                              f"{e.get('salinity_psu', DEFAULT_SALINITY_PSU):g}, which give {implied:.1f} m/s: geometry uses the first, absorption the "
                              "second. Leave one out, or name sound_speed_m_s under the environment's `overrides` with the reason", stacklevel=3)
        if prof is not None and not (min(prof[1]) - 1e-6 <= float(c) <= max(prof[1]) + 1e-6) and "sound_speed_m_s" not in overrides:
            raise EnvironmentError(f"{where}: sound_speed_m_s {float(c):g} is outside its own profile ({min(prof[1]):g} to {max(prof[1]):g} m/s)")
    out["sound_speed"] = c
    for key, name in (("temperature", "temperature"), ("salinity", "salinity"), ("wind_speed", "wind_speed")):
        if key not in out:
            defaulted.append(name)
    out["defaulted"] = defaulted
    out["_resolved"] = True
    return out


def water(env: dict) -> tuple:
    """(temperature C, salinity PSU, depth m, pH) the absorption formulas take, the stated defaults filled in
    (`DEFAULT_TEMPERATURE_C` and the rest: the one place they are written)."""
    return (env.get("temperature", DEFAULT_TEMPERATURE_C), env.get("salinity", DEFAULT_SALINITY_PSU),
            env.get("depth", DEFAULT_REFERENCE_DEPTH_M), env.get("ph", DEFAULT_PH))


def absorption_db_per_m(env: dict, frequency, model: str | None = None):
    """Absorption (dB/m) at `frequency` in this environment's water, by `model` or the environment's own."""
    return acoustics.absorption(frequency, *water(env), model or env.get("absorption") or DEFAULT_ABSORPTION)


# --- a scenario's use of its environment --------------------------------------------------------------

class SiteNotSimulatedWarning(UserWarning):
    """A site value (a key of the scenario's `environment`) that the scenario's tier does not put into the simulation
    (sonar-kvjc, the owner's "equivalence across families", 2026-12-04: an option is honoured, or refused or said
    loudly, never dropped without a word). Said once per scenario and key; `apply_to_scenario` also lists the keys in
    the result's `_environment_unused`. Naming the key under `environment_overrides` with its reason states the drop
    instead (no warning; the key is then listed under `_environment_stated`)."""


class _Site:
    """Gives site values to a scenario's blocks and keeps count of what was typed against them."""

    def __init__(self, overrides, name: str = ""):
        if isinstance(overrides, list):
            overrides = {str(k): "" for k in overrides}
        self.overrides = dict(overrides or {})
        self.used = set()
        self.problems = []
        self.filled = []
        self.unused = []                 # site keys the tier does not simulate, said (SiteNotSimulatedWarning)
        self.stated = []                 # the same, stated under environment_overrides
        self.name = name

    def not_simulated(self, key: str, text: str) -> None:
        """The site's `key` does not reach the simulation at this tier: a SiteNotSimulatedWarning naming it (and what
        to do), unless `environment_overrides` names `key` (the scenario then states the drop with its reason)."""
        if key in self.overrides:
            self.used.add(key)
            self.stated.append(key)
            return
        self.unused.append(key)
        warnings.warn(f"scenario {self.name!r}: {key}: {text}", SiteNotSimulatedWarning, stacklevel=4)

    def take(self, block: dict, key: str, value, path: str, what: str) -> None:
        """`block[key]` from the environment's `value` when the block does not give it; when it does and the two
        differ, a problem unless `path` is a named override."""
        if value is None:
            return
        if key not in block:
            block[key] = copy.deepcopy(value)
            self.filled.append(path)
        elif block[key] is None:
            pass                # an explicit null says "not in this run" (propagation.bottom_z: null: the surface alone)
        elif not _same(block[key], value):
            self.differs(path, f"{block[key]!r} here, {value!r} from {what}")

    def differs(self, path: str, text: str) -> None:
        if path in self.overrides:
            self.used.add(path)
        else:
            self.problems.append(f"{path}: {text}")


def _reverb_boundary(item: dict) -> str | None:
    """Which boundary a reverberation item lies on: `boundary: surface | bottom`, else by its model."""
    if item.get("boundary") is not None:
        if item["boundary"] not in ("surface", "bottom"):
            raise EnvironmentError(f"reverberation: boundary {item['boundary']!r}: surface or bottom")
        return str(item["boundary"])
    model = item.get("model", "lambert")
    if model in SURFACE_REVERB_MODELS:
        return "surface"
    if model in BOTTOM_REVERB_MODELS:
        return "bottom"
    return None


def _refuse_above_surface(cfg: dict, top: float, tier: str) -> None:
    """A platform (start, legs) or a placed scatterer above the sea surface (z < `top`, z down) under a tier with a
    surface: refused (sonar-kvjc, finding 11; a seabed-origin scene, z = 0 at the bed, run on such a tier)."""
    plat = cfg.get("platform") or {}
    zs = [("platform.position", (plat.get("position") or [0.0, 0.0, 0.0])[2])]
    zs += [(f"platform.legs[{i}].start", leg["start"][2]) for i, leg in enumerate(plat.get("legs") or []) if leg.get("start") is not None]
    for i, item in enumerate(cfg.get("scene") or []):
        if item.get("type") in ("sea_surface", "seafloor", "rocks", "ship_wake"):
            continue
        for key in ("position", "centre", "center"):
            if isinstance(item.get(key), (list, tuple)) and len(item[key]) == 3:
                zs.append((f"scene[{i}].{key}", item[key][2]))
        if isinstance(item.get("positions"), (list, tuple)):
            zs += [(f"scene[{i}].positions[{j}]", p[2]) for j, p in enumerate(item["positions"])
                   if isinstance(p, (list, tuple)) and len(p) == 3]
    above = [(w, float(z)) for w, z in zs if float(z) < top - 1e-9]
    if above:
        raise EnvironmentError(f"scenario {cfg.get('name', '')!r}: fidelity {tier!r} has a sea surface at z = {top:g} m (z down), and "
                               + ", ".join(f"{w} is at z = {z:g}" for w, z in above[:4]) + (" and more" if len(above) > 4 else "")
                               + ": above it. A scene written with z = 0 at the seabed (negative z up) must be re-framed to z = 0 at "
                               "the sea surface before it runs on a tier with a surface")


SURFACE_LOSS_MODES = ("spread", "coherent")


def _surface_loss_mode(prop: dict, cfg: dict) -> str:
    """`propagation.surface_loss` (taken out of the block: no provider takes it): `spread` (default) or `coherent`."""
    mode = prop.pop("surface_loss", "spread")
    if mode not in SURFACE_LOSS_MODES:
        raise EnvironmentError(f"scenario {cfg.get('name', '')!r}: propagation.surface_loss: {mode!r}; one of {', '.join(SURFACE_LOSS_MODES)}")
    return mode


def _spread_surface(cfg: dict, wind, site) -> None:
    """The site's wind on the surface bounces as the energy-aware default (sonar-kvjc, A): `time_spread.surface` with the
    site's wind (sim/timespread.py: the coherent part exp(-Gamma^2) of the intensity stays on the specular ray, the
    incoherent rest arrives as taps spread in delay after it, TR 0702 eqs. 89-103 `confirmed`, facet model `ours`). A
    surface-bounce path at high Gamma therefore arrives spread and decorrelated, not removed."""
    spread = dict(cfg.get("time_spread") or {})
    spread["surface"] = {"wind_speed": float(wind)}
    cfg["time_spread"] = spread
    site.filled.append("time_spread.surface")


def apply_to_scenario(cfg: dict, env: dict, sonar=None) -> dict:
    """A copy of scenario `cfg` in which every block that needs a site value has it from the resolved environment
    `env` (`resolve`), in the explicit form the simulator has always read. Values typed in a block are kept; one that
    contradicts the environment raises `EnvironmentError` unless `environment_overrides` names it. The result's
    `_environment_filled` lists what came from the environment. Every reader of a scenario dict comes through here, so
    an unknown key at any level is refused here by name (config_keys.py, sonar-6u7a)."""
    from .config_keys import check_scenario
    cfg = dict(check_scenario(cfg))
    site = _Site(cfg.get("environment_overrides"), str(cfg.get("name", "")))
    wind = env.get("wind_speed")
    depth = env.get("site_water_depth", env.get("water_depth"))
    bottom = env.get("bottom")
    tier = cfg.get("fidelity", "free_field")
    surface_z = 0.0
    if env.get("profile_by_range") is not None and tier != "eigenray":
        # Only the eigenray tier (Bellhop) traces through a profile. The other tiers have one sound speed, the
        # environment's (the speed at the sonar), as they do beside a single `profile`; here that leaves out what the
        # scenario was written to show, so it is said.
        warnings.warn(f"scenario {cfg.get('name', '')!r}: the environment's water changes with range (profiles_by_range) and fidelity is {tier!r}, which has one "
                      f"sound speed: {env['sound_speed']:g} m/s (the speed at the sonar) is used everywhere and the change with range is NOT simulated. "
                      "Use fidelity: eigenray (Bellhop)", stacklevel=3)
    elif (env.get("profile") is not None and tier in ONE_SPEED_TIERS
          and float(np.ptp(np.asarray(env["profile"]["speed"], dtype=float))) > 0.0):
        # A depth profile under a tier with one sound speed (sonar-kvjc, finding 1): before, the profile was replaced
        # by the speed at the sonar without a word. No shipped scene does this (docs/SYSTEM_SUMMARY.md); it is said.
        site.not_simulated("environment.profile",
                           f"the environment's depth profile (thermocline) is NOT simulated: fidelity {tier!r} has one sound speed, "
                           f"{float(env['sound_speed']):g} m/s (the speed at the sonar), everywhere. Use fidelity: refracted (curved paths "
                           "through the profile, FLS and SAS scales) or eigenray (Bellhop)")

    # Absorption model: the environment's unless the scenario names one. A model is a choice of formula, not a
    # property of the site (the water it is evaluated in is: temperature, salinity, depth, pH), so a scenario's own
    # `absorption` simply wins: comparisons run one site under several models.
    if env.get("absorption") is not None and cfg.get("absorption") is None:
        cfg["absorption"] = env["absorption"]

    # propagation
    if tier == "free_field" and depth is not None:
        # sonar-kvjc, finding 3: the free field is the direct path alone; before, a site bed was left out of the paths
        # without a word (reverberation items and scene `seafloor` items still take it, below and in the scene).
        site.not_simulated("environment.water_depth_m",
                           f"the site's bed ({float(depth):g} m" + (f", bottom {bottom!r}" if isinstance(bottom, str) else (", an inline bottom" if bottom else ""))
                           + ") is NOT in the paths of fidelity 'free_field' (the direct path only: no bottom or surface bounce; "
                           "reverberation and scene seafloor items still use the bed). Use fidelity: image_source to put the bed and the "
                           "sea surface in the paths")
    if tier == "sediment" and bottom is not None and (cfg.get("propagation") or {}).get("penetration", "constant") == "constant":
        # sonar-kvjc, finding 6: with the default penetration the tier takes `sediment_speed` and a constant
        # transmission; the site's sediment does not set the buried echo. Said; `penetration: fluid` takes it.
        site.not_simulated("environment.bottom",
                           f"the site's bottom ({bottom!r}) is NOT used by fidelity 'sediment' with penetration "
                           "'constant' (only propagation.sediment_speed and a constant transmission). Set propagation.penetration: "
                           "fluid (or rough) to take the site's sediment")
    spread_surface = bool((cfg.get("time_spread") or {}).get("surface"))
    if tier == "image_source":
        prop = dict(cfg.get("propagation") or {})
        surface_z = prop.get("surface_z", 0.0)
        site.take(prop, "bottom_z", depth, "propagation.bottom_z", "environment.water_depth_m")
        if prop.get("bottom_z") is not None and "bottom_coefficient" not in prop and bottom is not None:
            site.take(prop, "bottom", {"sediment": bottom} if isinstance(bottom, str) else bottom, "propagation.bottom", "environment.bottom")
        # The site's wind on the surface bounces (sonar-kvjc, finding 2; on by default since the owner's decision of
        # 2026-12-04, "switch them on directly in the existing scenes too"): the eigenray tier's coherent loss at each
        # surface bounce (sim/propagation.py ImageSourceProvider `wind_speed`). A typed number is checked against the
        # site, as for the eigenray tier; `site` takes the site's; an explicit null is the flat surface of before
        # (R = -1, the opt-out, stated in the scenario). With time_spread.surface the wrapper takes the loss and its
        # spread instead (sim/timespread.py), as before. Tilted planes cannot take it (refused by the provider): said.
        general = prop.get("bottom_slope") is not None or any("normal" in w for w in prop.get("walls") or [])
        mode = _surface_loss_mode(prop, cfg)
        if prop.get("wind_speed") == "site":
            if wind is None:
                raise EnvironmentError(f"scenario {cfg.get('name', '')!r}: propagation.wind_speed: site needs environment.wind_speed_m_s (or sea_state)")
            prop["wind_speed"] = float(wind)
            site.filled.append("propagation.wind_speed")
        elif "wind_speed" in prop:
            site.take(prop, "wind_speed", wind, "propagation.wind_speed", "environment.wind_speed_m_s")
        elif wind is not None and float(wind) > 0.0 and surface_z is not None and not spread_surface:
            if general:
                site.not_simulated("propagation.wind_speed",
                                   f"the site's wind ({float(wind):g} m/s) is NOT on the image_source paths: with bottom_slope or a "
                                   "{point, normal} wall the surface reflects flat (R = -1) with no coherent loss. State it with "
                                   "propagation.wind_speed: null")
            elif mode == "coherent":
                # `propagation.surface_loss: coherent`: the coherent-only factor exp(-Gamma^2/2) per bounce, the form of
                # the first sonar-kvjc commit (it removes the scattered energy from the path: it overstates the loss)
                prop["wind_speed"] = float(wind)
                site.filled.append("propagation.wind_speed")
            else:
                _spread_surface(cfg, wind, site)
                spread_surface = True
        if sonar is not None and ((prop.get("wind_speed") is not None and float(prop["wind_speed"]) > 0.0)
                                  or prop.get("include_head_wave")):          # sonar-zbnm: the head wave's 1 / f
            site.take(prop, "frequency", float(sonar.center_frequency), "propagation.frequency", "the sonar's band centre")
        cfg["propagation"] = prop
    elif tier == "refracted":
        # Curved paths through the environment's depth profile (opt-in, sonar-xp9i phase 1; sim/refraction.py): the
        # image-source tier's boundaries, the profile, and what the provider needs to correct the kernel's absorption
        # to the one along the arc (the kernel's water and model; the band centre).
        prop = dict(cfg.get("propagation") or {})
        site.take(prop, "bottom_z", depth, "propagation.bottom_z", "environment.water_depth_m")
        if prop.get("bottom_z") is not None and "bottom_coefficient" not in prop and bottom is not None:
            site.take(prop, "bottom", {"sediment": bottom} if isinstance(bottom, str) else bottom, "propagation.bottom", "environment.bottom")
        mode = _surface_loss_mode(prop, cfg)
        if "wind_speed" in prop and prop["wind_speed"] is None:
            prop.pop("wind_speed")                        # the opt-out: the flat surface, stated in the scenario
        elif wind is not None and float(wind) > 0.0 and prop.get("surface_z", 0.0) is not None and not spread_surface:
            if mode == "coherent":
                # the refracted tier has no coherent-only loss of its own (its tracer is the sonar-1b94 package's): said
                site.not_simulated("propagation.wind_speed",
                                   f"the site's wind ({float(wind):g} m/s) is NOT on the refracted paths with surface_loss: coherent (the tier has "
                                   "no coherent-only loss); leave surface_loss out for the time-spread surface")
            else:
                # sonar-kvjc, A: the energy-aware default, as on image_source and the Bellhop tiers (the wrapper takes the
                # refracted tier's surface speed itself, sim/timespread.py `wrap`)
                _spread_surface(cfg, wind, site)
                spread_surface = True
        prof = None if env.get("profile") is None else (env["profile"]["depth"], env["profile"]["speed"])
        if prof is None and prop.get("profile") is None:
            raise EnvironmentError(f"scenario {cfg.get('name', '')!r}: fidelity refracted needs a sound-speed profile (environment.profile)")
        if prof is not None:
            site.take(prop, "profile", {"depth": [float(v) for v in prof[0]], "speed": [float(v) for v in prof[1]]},
                      "propagation.profile", "environment.profile")
        if sonar is not None:
            site.take(prop, "frequency", float(sonar.center_frequency), "propagation.frequency", "the sonar's band centre")
            if "absorption" not in prop and (cfg.get("absorption") or env.get("absorption")) not in (None, "none"):
                prop["absorption"] = {"model": cfg.get("absorption") or env.get("absorption"), "water": list(water(env)),
                                      "frequency": float(sonar.center_frequency)}
                site.filled.append("propagation.absorption")
        # sonar-mrjd: the scenario's one bed (`bathymetry`) under the curved paths too (N x 2-D over each bearing's
        # section, sim/refraction_bed.py). No refracted scene before wave 10 has `bathymetry`, so none moves.
        if cfg.get("bathymetry") is not None and prop.get("bottom_z") is not None:
            site.take(prop, "bathymetry", cfg.get("bathymetry"), "propagation.bathymetry", "bathymetry")
        cfg["propagation"] = prop
    elif tier == "sediment" and (cfg.get("propagation") or {}).get("penetration") in ("fluid", "rough"):
        # Opt-in fluid penetration (G-3; `rough`, G-13, adds roughness scattering): the sediment is the environment's
        # bottom unless the scenario gives one, and the attenuation is taken at the sonar's band centre, as for the
        # eigenray tier. With the default
        # (`penetration` absent or `constant`) nothing is filled in: the tier takes neither.
        prop = dict(cfg["propagation"])
        if bottom is not None:
            site.take(prop, "bottom", {"sediment": bottom} if isinstance(bottom, str) else bottom, "propagation.bottom", "environment.bottom")
        if sonar is not None:
            site.take(prop, "frequency", float(sonar.center_frequency), "propagation.frequency", "the sonar's band centre")
        cfg["propagation"] = prop
    elif tier in ("eigenray", "eigenray3d"):
        # eigenray3d (Bellhop3D, opt-in) takes the same ocean; its bed is `propagation.bathymetry` (3-D), not a profile.
        prop = dict(cfg.get("propagation") or {})
        ocean = dict(prop.get("environment") or {})
        where = "propagation.environment"
        if ocean.get("bathymetry") is not None and "depth" in ocean:
            # A bottom whose depth changes with range: the ocean's `depth` is the deepest point of the profile and the
            # environment's water depth is the depth at the sonar. The first must not be shallower than the second.
            if depth is not None and float(ocean["depth"]) < float(depth) - 1e-9:
                site.differs(f"{where}.depth", f"{ocean['depth']!r} here is shallower than {depth!r} from environment.water_depth_m")
        else:
            site.take(ocean, "depth", depth, f"{where}.depth", "environment.water_depth_m")
        if env.get("profile") is not None:
            site.take(ocean, "ssp_depth", env["profile"]["depth"], f"{where}.ssp_depth", "environment.profile")
            site.take(ocean, "ssp_speed", env["profile"]["speed"], f"{where}.ssp_speed", "environment.profile")
            if env.get("profile_by_range") is not None:
                site.take(ocean, "ssp_range", env["profile_by_range"]["range"], f"{where}.ssp_range", "environment.profiles_by_range")
                site.take(ocean, "ssp_speed_by_range", env["profile_by_range"]["speed"], f"{where}.ssp_speed_by_range", "environment.profiles_by_range")
        else:
            if ocean.get("ssp_speed") is not None:
                # a profile typed here beside the environment's one speed: that speed is the one at the sonar, and must be a speed of the profile
                if not (min(ocean["ssp_speed"]) - 1e-6 <= float(env["sound_speed"]) <= max(ocean["ssp_speed"]) + 1e-6):
                    site.differs(f"{where}.ssp_speed", f"{min(ocean['ssp_speed'])!r} to {max(ocean['ssp_speed'])!r} here, {env['sound_speed']!r} from environment.sound_speed_m_s")
            else:
                site.take(ocean, "sound_speed", env["sound_speed"], f"{where}.sound_speed", "environment.sound_speed_m_s")
        typed_bottom = [k for k in ("bottom_speed", "bottom_density", "bottom_attenuation", "sediment") if k in ocean]
        if isinstance(bottom, str):
            if not typed_bottom:
                ocean["sediment"] = bottom
            elif ocean.get("sediment") != bottom:
                site.differs(f"{where}.bottom", f"{ {k: ocean[k] for k in typed_bottom} } here, sediment {bottom!r} from environment.bottom")
        elif isinstance(bottom, dict):
            if "sediment" in ocean:
                site.differs(f"{where}.bottom", f"sediment {ocean['sediment']!r} here, {bottom!r} from environment.bottom")
            else:
                for key in ("speed", "density", "attenuation"):
                    site.take(ocean, f"bottom_{key}", bottom.get(key), f"{where}.bottom_{key}", "environment.bottom")
                # sonar-kvjc, finding 5: an inline bottom's shear and layers go to Bellhop (and Bellhop3D) as the
                # image_source and refracted tiers take them (OceanEnvironment `bottom_shear_speed`,
                # `bottom_shear_attenuation`, `layers`); before, they were dropped without a word. No shipped scene's
                # inline bottom has them (tests/python/test_site_equivalence.py holds it), so no shipped record moves.
                for key, target in (("shear_speed", "bottom_shear_speed"), ("shear_attenuation", "bottom_shear_attenuation"),
                                    ("layers", "layers")):
                    site.take(ocean, target, bottom.get(key), f"{where}.{target}", "environment.bottom")
        if ocean:
            prop["environment"] = ocean
        if sonar is not None:
            site.take(prop, "frequency", float(sonar.center_frequency), "propagation.frequency", "the sonar's band centre")
            if "max_range" not in prop:
                start, n = sonar.window(env["sound_speed"])
                prop["max_range"] = float(np.ceil(1.1 * 0.5 * env["sound_speed"] * (start + n / sonar.sample_rate)))
                site.filled.append("propagation.max_range")
        mode = _surface_loss_mode(prop, cfg)
        typed_wind = "wind_speed" in prop
        site.take(prop, "wind_speed", wind, "propagation.wind_speed", "environment.wind_speed_m_s")
        if typed_wind and prop.get("wind_speed") is None:
            prop.pop("wind_speed")                        # the opt-out: Bellhop's flat pressure-release surface, stated
        if (mode == "spread" and not typed_wind and wind is not None and float(wind) > 0.0 and not spread_surface):
            # sonar-kvjc, A: the same energy-aware default as image_source, so the tiers agree. The wrapper takes the
            # provider's coherent loss over (sim/timespread.py `wrap`: Bellhop's own factor is set to 0 and the split is
            # the wrapper's, with the speeds at the ocean's surface). `surface_loss: coherent` keeps Bellhop's
            # coherent-only factor alone, as before sonar-kvjc.
            _spread_surface(cfg, wind, site)
            spread_surface = True
        if tier == "eigenray3d" or (tier == "eigenray" and cfg.get("bathymetry") is not None
                                     and (prop.get("environment") or {}).get("bathymetry") is None):
            site.take(prop, "bathymetry", cfg.get("bathymetry"), "propagation.bathymetry", "bathymetry")
        cfg["propagation"] = prop

    # sonar-kvjc, finding 11: 22 scenes put z = 0 at the seabed (the platform at negative z) until D-352 moved them to
    # the surface frame; their tiers have no surface. Under a tier with a sea surface at z = 0 such a scene would put the
    # surface on the seabed: refused (a scene a user writes in that frame still is).
    if tier in ("image_source", "refracted", "eigenray", "eigenray3d"):
        top = 0.0 if tier not in ("image_source", "refracted") else (cfg.get("propagation") or {}).get("surface_z", 0.0)
        if top is not None:
            _refuse_above_surface(cfg, float(top), tier)

    # `reverberation: site`: the items follow from the environment's bottom and wind by the one rule (`boundary_scattering`),
    # what is not included is said. Opt-in: a scenario that types its items (or none) is read as before.
    if isinstance(cfg.get("reverberation"), str):
        if cfg["reverberation"] != "site":
            raise EnvironmentError(f"scenario {cfg.get('name', '')!r}: reverberation: {cfg['reverberation']!r}; give a list of items, or `site` (the environment's boundaries)")
        if sonar is None:
            raise EnvironmentError(f"scenario {cfg.get('name', '')!r}: reverberation: site needs the sonar (its band centre)")
        found = boundary_scattering(env, float(sonar.center_frequency), f"scenario {cfg.get('name', '')!r}")
        for side in ("bottom", "surface"):
            if found["notes"][side]:
                warnings.warn(f"scenario {cfg.get('name', '')!r}: {side} reverberation {found['notes'][side]}", stacklevel=3)
        cfg["reverberation"] = found["items"]
        site.filled.append("reverberation")

    # One bed (`bathymetry`, a sim/bathymetry.py description at the top of a scenario; D-73's "one description"):
    # the eigenray3d provider (above), every reverberation item on the bottom and every point-scatterer seafloor take
    # it unless they give their own (which must then be the same). Absent, nothing here runs.
    shared_bed = cfg.get("bathymetry")
    if shared_bed is not None:
        if cfg.get("scene"):
            items = []
            for i, item in enumerate(cfg["scene"]):
                item = dict(item)
                if item.get("type") == "seafloor":
                    site.take(item, "bathymetry", shared_bed, f"scene[{i}].bathymetry", "bathymetry")
                items.append(item)
            cfg["scene"] = items
        if cfg.get("reverberation"):
            items = []
            for i, item in enumerate(cfg["reverberation"]):
                item = dict(item)
                if (item.get("model", "lambert") != "volume" and _reverb_boundary(item) != "surface"
                        and "boundary_z" not in item):
                    site.take(item, "bathymetry", shared_bed, f"reverberation[{i}].bathymetry", "bathymetry")
                items.append(item)
            cfg["reverberation"] = items

    # time spreading
    if cfg.get("time_spread"):
        spread = dict(cfg["time_spread"])
        surf = spread.get("surface")
        if surf is True:
            surf = {}
            if wind is None and env.get("rms_wave_height") is None:
                raise EnvironmentError("time_spread.surface: true needs environment.wind_speed_m_s (or sea_state) or rms_wave_height_m")
        if isinstance(surf, dict) and (surf or spread.get("surface") is True):
            surf = dict(surf)
            if not any(k in surf for k in ("rms_height", "mean_square_slope", "rms_vertical_speed")) or "wind_speed" in surf:
                site.take(surf, "wind_speed", wind, "time_spread.surface.wind_speed", "environment.wind_speed_m_s")
            site.take(surf, "rms_height", env.get("rms_wave_height"), "time_spread.surface.rms_height", "environment.rms_wave_height_m")
            loss = surf.get("bubble_loss_db")
            if "bubble_loss_db" in surf and loss is None:
                # the opt-out: no bubble loss, stated in the scenario (the time-spread wrapper takes no null)
                surf.pop("bubble_loss_db")
                if env.get("bubble_model"):
                    site.stated.append("environment.bubble_model")
            elif loss == "site" or (loss is None and "bubble_loss_db" not in surf and env.get("bubble_model")):
                # sonar-kvjc, finding 4: the environment's bubble law at each surface bounce of the time-spread paths,
                # as the planners take it. Filled when the scene does not type the loss (`site` says so explicitly;
                # an explicit null leaves it out). No shipped scene moves: the one with a law and time_spread.surface
                # (flank_12km_deep_sea_state_5) types the same law by hand (docs/SYSTEM_SUMMARY.md).
                if not env.get("bubble_model"):
                    raise EnvironmentError(f"scenario {cfg.get('name', '')!r}: time_spread.surface.bubble_loss_db: site needs environment.bubble_model")
                surf["bubble_loss_db"] = {"model": str(env["bubble_model"])}
                site.filled.append("time_spread.surface.bubble_loss_db")
            elif loss is not None and env.get("bubble_model") and not (isinstance(loss, dict) and loss.get("model") == env["bubble_model"]):
                site.differs("time_spread.surface.bubble_loss_db", f"{loss!r} here, model {env['bubble_model']!r} from environment.bubble_model")
            spread["surface"] = surf
        cfg["time_spread"] = spread
    if env.get("bubble_model") and tier not in ("free_field", "sediment"):
        # sonar-kvjc, finding 4: the environment's bubble law reaches the simulation only through time_spread.surface
        # (sim/timespread.py `bubble_loss_db`, filled above); before, a site with one and no such section simulated no
        # bubble loss without a word (the planners do apply it). Without the section it cannot be applied: said.
        ts_surf = (cfg.get("time_spread") or {}).get("surface")
        if not (isinstance(ts_surf, dict) and ts_surf.get("bubble_loss_db") is not None) and "environment.bubble_model" not in site.stated:
            site.not_simulated("environment.bubble_model",
                               f"the site's bubble law ({env['bubble_model']!r}) is NOT simulated: no bubble loss at the surface bounces "
                               "(it is applied with the surface's time spreading). Add time_spread.surface (it then takes the law), "
                               "or state the drop under environment_overrides")

    # reverberation
    if cfg.get("reverberation"):
        items = []
        for i, item in enumerate(cfg["reverberation"]):
            item = dict(item)
            where = f"reverberation[{i}]"
            side = _reverb_boundary(item)
            model = item.get("model", "lambert")
            if model != "volume" and item.get("bathymetry") is None:
                if "boundary_z" not in item:
                    z = surface_z if side == "surface" else depth
                    if z is not None:
                        item["boundary_z"] = float(z)
                        site.filled.append(f"{where}.boundary_z")
                elif depth is not None:
                    z = float(item["boundary_z"])
                    on_surface, on_bottom = _same(z, float(surface_z)), _same(z, float(depth))
                    if model in SURFACE_REVERB_MODELS and not on_surface:
                        site.differs(f"{where}.boundary_z", f"{z!r} here, a surface law belongs at {surface_z!r}")
                    elif model not in SURFACE_REVERB_MODELS and not (on_bottom or (on_surface and model == "lambert")):
                        site.differs(f"{where}.boundary_z", f"{z!r} here, {depth!r} from environment.water_depth_m")
            if model in SURFACE_REVERB_MODELS:
                site.take(item, "wind_speed", wind, f"{where}.wind_speed", "environment.wind_speed_m_s")
            if model == "fluid_sediment" and isinstance(bottom, str) and "sediment" not in item and not all(k in item for k in ("rho", "nu", "delta", "w2", "gamma2", "sigma2")):
                item["sediment"] = bottom
                site.filled.append(f"{where}.sediment")
            if env.get("reverberation_k_shape") is not None and (item.get("statistics") or {}).get("model") != "k":
                site.take(item, "k_shape", env["reverberation_k_shape"], f"{where}.k_shape", "environment.reverberation_k_shape")
            if env.get("reverberation_correlation_length_m") is not None:
                site.take(item, "correlation_length_m", env["reverberation_correlation_length_m"],
                          f"{where}.correlation_length_m", "environment.reverberation_correlation_length_m")
            item.pop("boundary", None)
            items.append(item)
        cfg["reverberation"] = items

    # ambient noise
    rx = cfg.get("receiver") or {}
    noise = rx.get("ambient_noise")
    if noise is True or noise == "environment":
        noise = {"model": "wenz"}
    if isinstance(noise, dict) and noise and noise.get("model", "wenz") == "wenz" and "level_db" not in noise:
        noise = dict(noise)
        site.take(noise, "wind_speed", wind, "receiver.ambient_noise.wind_speed", "environment.wind_speed_m_s")
        site.take(noise, "shipping", env.get("shipping"), "receiver.ambient_noise.shipping", "environment.shipping")
        noise.setdefault("wind_speed", DEFAULT_WIND_SPEED_M_S)          # nobody said: the one stated default
        noise.setdefault("shipping", DEFAULT_SHIPPING)
    if noise is not rx.get("ambient_noise"):
        cfg["receiver"] = {**rx, "ambient_noise": noise}

    if site.problems:
        raise EnvironmentError(f"scenario {cfg.get('name', '')!r}: typed values contradict the environment (change them, leave them out, or name each under "
                               "`environment_overrides` with its reason): " + "; ".join(site.problems))
    stale = sorted(set(site.overrides) - site.used)
    if stale:
        warnings.warn(f"scenario {cfg.get('name', '')!r}: environment_overrides names {stale}, which no longer differ from the environment "
                      "(or are not keys that take a site value)", stacklevel=2)
    cfg["_environment_filled"] = site.filled
    # Site keys the tier does not simulate (sonar-kvjc): said (`_environment_unused`) or stated under
    # environment_overrides (`_environment_stated`). Added only when there are some, so that a scenario with none
    # expands to the mapping it always did.
    if site.unused:
        cfg["_environment_unused"] = list(site.unused)
    if site.stated:
        cfg["_environment_stated"] = list(site.stated)
    return cfg


def expand_scenario(cfg: dict) -> dict:
    """A scenario configuration in the explicit form: the environment resolved (`resolve`, strict) and every block
    holding its site values (`apply_to_scenario`). This is what `config.load_scenario_config` returns, so that code
    which reads a scenario (`cfg["environment"]["sound_speed"]`, `cfg["propagation"]["bottom_z"]`,
    `cfg["reverberation"][0]["wind_speed"]`) finds the values wherever the file took them from. Running the result
    gives the same records as running the file. To change the site of a loaded scenario, pass the change as an
    override to the loader (`load_scenario_config(name, {"environment": {"water_depth_m": 45.0}})`), not by editing
    the expanded mapping: a value edited there contradicts the blocks already filled from it, and is reported."""
    from .sonar import SonarModel
    cfg = acoustics.resolve_sea_state(cfg)
    env = resolve(cfg.get("environment"), strict=True)
    sonar = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides")) if cfg.get("sonar") is not None else None
    out = apply_to_scenario(cfg, env, sonar)
    out["environment"] = env
    return out


# --- Clean-room ocean, CTD cast, live cast blending, bathymetry & CRUST1.0 feed hooks -----------------


def from_feeds(
    name: str,
    *,
    ssp_profile: dict,
    water_depth_m: float | None = None,
    seabed: dict | None = None,
    bathymetry: dict | None = None,
    wind_speed_m_s: float = DEFAULT_WIND_SPEED_M_S,
    shipping: float = DEFAULT_SHIPPING,
    reference_depth_m: float = DEFAULT_REFERENCE_DEPTH_M,
) -> dict:
    """Build a canonical `FIELDS`-compliant environment mapping from `environment_feeds` outputs."""
    from .environment_feeds import build_environment_config

    return build_environment_config(
        name,
        ssp_profile=ssp_profile,
        water_depth_m=water_depth_m,
        seabed=seabed,
        bathymetry=bathymetry,
        wind_speed_m_s=wind_speed_m_s,
        shipping=shipping,
        reference_depth_m=reference_depth_m,
    )


def __getattr__(attr: str):
    """Lazy re-export of `gpusonar.environment_feeds` loaders so `import gpusonar.environment` stays fast."""
    _feed_exports = {
        "blend_live_cast_into_profile",
        "build_environment_config",
        "load_ctd_cast",
        "load_gebco_bathymetry",
        "load_woa23_profile",
        "lookup_seabed_and_crust",
        "parse_crust1_tile",
        "resolve_ssp_ladder",
        "seawater_sound_speed",
    }
    if attr in _feed_exports:
        from . import environment_feeds

        return getattr(environment_feeds, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {attr!r}")

