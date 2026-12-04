"""Wind and wave feeds: public, no-account sources, read into the inputs the suite already takes (opt-in; sonar-z5oc).

Offline by default, as `environment_feeds` (D-299 to D-303): every parser reads text or a local file; a URL is fetched
only with `allow_network=True` (`tools/fetch_metocean.py --live`), with a generic client name and nothing about the
user or the project in the request, and cached on disk by the URL's hash. Downloaded data is never committed. The
parsers are tested offline against small synthetic files written in the served format (tests/python/test_metocean_feeds.py);
NONE of the fetchers has been run against the live services from this session (its network does not reach them).

Sources (the formats were written from the services' public descriptions, not from anyone's code):

  NOAA NDBC "realtime2" standard meteorological files   https://www.ndbc.noaa.gov/data/realtime2/<STATION>.txt
      two header lines ("#YY MM DD hh mm WDIR WSPD GST WVHT DPD APD MWD PRES ATMP WTMP DEWP VIS PTDY TIDE" and the
      units line), then one row per observation, newest first, "MM" for missing. Columns are found by name, so an
      added or reordered column does not break the reader. US Government data (public domain). Host: www.ndbc.noaa.gov.
      Unconfirmed: the column list is as remembered from NDBC's measurement descriptions page, not opened here.
      WSPD is at the buoy's anemometer height (a few metres; not in the file), not at 10 m: no height correction is
      applied (`wind_height_note`).
  Open-Meteo JSON APIs (no key for non-commercial use; data CC BY 4.0 with attribution; commercial use needs their
      paid plan: the owner decides) hosts: api.open-meteo.com (forecast wind), archive-api.open-meteo.com (past wind),
      marine-api.open-meteo.com (waves). Response {"hourly": {"time": [...], "<variable>": [...]}, "hourly_units": {...}}.
      Variables asked: wind_speed_10m (with wind_speed_unit=ms), wave_height (significant, m), wave_peak_period (s).
      Unconfirmed: terms and variable names as remembered from their documentation, not opened here.
  Not usable here (an account or a key is needed): Copernicus Marine, ERA5 (Copernicus Climate Data Store),
      ECMWF open charts API keys, Stormglass and similar.

Mapping onto what the suite reads (`environment.FIELDS`; `build_environment_fields`):

  wind speed (m/s, 10 m)       -> wind_speed_m_s: Wenz wind term, bubble loss law, surface scattering, the wind law
  significant wave height H_s  -> rms_wave_height_m = H_s / 4 (the field's own definition in environment.FIELDS; the
                                  Pierson-Moskowitz relation of acoustics.rms_wave_height uses the same quarter)
  peak period T_p              -> not an input of the suite; reported with the wind of a fully developed sea of that
                                  peak, U = 0.877 g T_p / (2 pi) (the Pierson-Moskowitz peak of sim/scene.py: ours),
                                  so a swell-dominated sea (T_p far above the local wind's) can be seen
  sea state                    -> NOT derived from H_s here: the WMO table was not read in a source (the suite's
                                  sea_state -> wind table is UnderwaterAcoustics.jl's, acoustics.SEA_STATE_WIND_SPEED)
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import pathlib
import urllib.parse
import urllib.request

import numpy as np

CLIENT_NAME = "gpusonar-metocean/1.0"           # generic: nothing about the user or the project
NDBC_HOST = "www.ndbc.noaa.gov"
OPEN_METEO_HOSTS = {"wind": "api.open-meteo.com", "wind_archive": "archive-api.open-meteo.com", "waves": "marine-api.open-meteo.com"}
HOSTS = (NDBC_HOST, *OPEN_METEO_HOSTS.values())
PM_PEAK_CONSTANT = 0.877                        # omega_p = 0.877 g / U (sim/scene.py wave_components)
GRAVITY = 9.81
wind_height_note = "NDBC WSPD is measured at the buoy's anemometer height (not stated in the file), not at 10 m; no height correction is applied"


# --- fetching (opt-in) -----------------------------------------------------------------------------------------

def ndbc_url(station: str) -> str:
    s = str(station).strip().upper()
    if not s.isalnum():
        raise ValueError(f"NDBC station {station!r}: letters and digits only")
    return f"https://{NDBC_HOST}/data/realtime2/{s}.txt"


def _dates(start, end):
    return [(d if isinstance(d, str) else d.isoformat())[:10] for d in (start, end)]


def open_meteo_wind_url(lat: float, lon: float, start=None, end=None, archive: bool = False) -> str:
    """Hourly 10 m wind in m/s: the forecast API, or the archive API (`archive=True`, past dates)."""
    q = {"latitude": f"{float(lat):.4f}", "longitude": f"{float(lon):.4f}", "hourly": "wind_speed_10m", "wind_speed_unit": "ms", "timezone": "GMT"}
    if start is not None:
        q["start_date"], q["end_date"] = _dates(start, end or start)
    host = OPEN_METEO_HOSTS["wind_archive" if archive else "wind"]
    return f"https://{host}/v1/{'archive' if archive else 'forecast'}?" + urllib.parse.urlencode(q)


def open_meteo_waves_url(lat: float, lon: float, start=None, end=None) -> str:
    """Hourly significant wave height (m) and peak period (s)."""
    q = {"latitude": f"{float(lat):.4f}", "longitude": f"{float(lon):.4f}", "hourly": "wave_height,wave_peak_period", "timezone": "GMT"}
    if start is not None:
        q["start_date"], q["end_date"] = _dates(start, end or start)
    return f"https://{OPEN_METEO_HOSTS['waves']}/v1/marine?" + urllib.parse.urlencode(q)


def fetch_text(source, *, allow_network: bool = False, cache_dir=None, timeout_s: float = 30.0) -> str:
    """The text of a local file, or of a URL when `allow_network` (cached under `cache_dir` by the URL's SHA-256)."""
    s = str(source)
    if not s.startswith(("http://", "https://")):
        return pathlib.Path(s).read_text(encoding="utf-8")
    host = urllib.parse.urlparse(s).hostname
    if host not in HOSTS:
        raise PermissionError(f"{host!r} is not one of the metocean feed hosts ({', '.join(HOSTS)})")
    cached = pathlib.Path(cache_dir) / (hashlib.sha256(s.encode()).hexdigest()[:24] + ".txt") if cache_dir else None
    if cached is not None and cached.exists():
        return cached.read_text(encoding="utf-8")
    if not allow_network:
        raise PermissionError(f"network fetch of {s!r} is off by default; pass allow_network=True (--live)")
    req = urllib.request.Request(s, headers={"User-Agent": CLIENT_NAME})
    with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:          # noqa: S310 (host checked above)
        text = resp.read().decode("utf-8")
    if cached is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(text, encoding="utf-8")
    return text


# --- parsers ---------------------------------------------------------------------------------------------------

def _num(token: str) -> float:
    return math.nan if token in ("MM", "", "NaN", "nan") else float(token)


def parse_ndbc_stdmet(text: str) -> dict:
    """An NDBC standard meteorological file -> {time: [UTC datetimes], wind_speed_m_s, gust_m_s, wind_dir_deg,
    significant_wave_height_m, dominant_period_s, average_period_s, wave_dir_deg} (arrays; NaN where "MM"), oldest
    first. Columns are found by their header names."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines or not lines[0].startswith("#"):
        raise ValueError("not an NDBC standard meteorological file: the first line is not its '#YY MM DD ...' header")
    names = lines[0].lstrip("#").split()
    want = {"WSPD": "wind_speed_m_s", "GST": "gust_m_s", "WDIR": "wind_dir_deg", "WVHT": "significant_wave_height_m",
            "DPD": "dominant_period_s", "APD": "average_period_s", "MWD": "wave_dir_deg"}
    time_cols = ["YY" if "YY" in names else "YYYY", "MM", "DD", "hh", "mm"]
    if any(c not in names for c in time_cols):
        raise ValueError(f"NDBC header lacks the time columns {time_cols}: {names}")
    rows = [ln.split() for ln in lines if not ln.startswith("#")]
    out = {"time": [], **{v: [] for v in want.values()}}
    for row in rows:
        if len(row) < len(names):
            raise ValueError(f"NDBC row has {len(row)} fields, the header {len(names)}: {' '.join(row)}")
        y, mo, d, h, mi = (int(row[names.index(c)]) for c in time_cols)
        out["time"].append(dt.datetime(y + (2000 if y < 100 else 0), mo, d, h, mi, tzinfo=dt.timezone.utc))
        for col, key in want.items():
            out[key].append(_num(row[names.index(col)]) if col in names else math.nan)
    order = np.argsort(np.array([t.timestamp() for t in out["time"]]), kind="stable")
    res = {"time": [out["time"][i] for i in order]}
    res.update({k: np.asarray(v, dtype=float)[order] for k, v in out.items() if k != "time"})
    res["source"] = "NOAA NDBC standard meteorological (realtime2)"
    res["wind_height_note"] = wind_height_note
    return res


def parse_open_meteo(text_or_mapping) -> dict:
    """An Open-Meteo hourly JSON response -> {time: [UTC datetimes], wind_speed_m_s, significant_wave_height_m,
    peak_period_s (each present when the response carries it), units: {...}}. A wind in km/h is refused (ask with
    wind_speed_unit=ms)."""
    data = json.loads(text_or_mapping) if isinstance(text_or_mapping, str) else dict(text_or_mapping)
    hourly, units = data.get("hourly"), data.get("hourly_units") or {}
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise ValueError("not an Open-Meteo hourly response: no hourly.time")
    out = {"time": [dt.datetime.fromisoformat(t).replace(tzinfo=dt.timezone.utc) for t in hourly["time"]], "units": dict(units)}
    for name, key, unit in (("wind_speed_10m", "wind_speed_m_s", "m/s"), ("wave_height", "significant_wave_height_m", "m"),
                            ("wave_peak_period", "peak_period_s", "s")):
        if name in hourly:
            if units.get(name) not in (None, unit):
                raise ValueError(f"Open-Meteo {name} in {units.get(name)!r}; the reader takes {unit}")
            out[key] = np.array([math.nan if v is None else float(v) for v in hourly[name]], dtype=float)
    out["source"] = "Open-Meteo (CC BY 4.0)"
    return out


# --- what the suite takes --------------------------------------------------------------------------------------

def conditions(series: dict, start=None, end=None) -> dict:
    """Medians over [start, end] (UTC datetimes; all of it when None) of a parsed series: wind_speed_m_s,
    significant_wave_height_m, peak_period_s (an NDBC file's dominant period), with how many values each rests on."""
    t = np.array([x.timestamp() for x in series["time"]])
    keep = np.ones(t.shape, dtype=bool)
    if start is not None:
        keep &= t >= start.timestamp()
    if end is not None:
        keep &= t <= end.timestamp()
    out = {"source": series.get("source"), "n_times": int(keep.sum())}
    for key, src in (("wind_speed_m_s", "wind_speed_m_s"), ("significant_wave_height_m", "significant_wave_height_m"),
                     ("peak_period_s", "peak_period_s" if "peak_period_s" in series else "dominant_period_s")):
        if src in series:
            v = np.asarray(series[src], dtype=float)[keep]
            v = v[np.isfinite(v)]
            out[key] = float(np.median(v)) if v.size else None
            out[f"n_{key}"] = int(v.size)
    if series.get("wind_height_note"):
        out["wind_height_note"] = series["wind_height_note"]
    return out


def fully_developed_wind_m_s(peak_period_s: float) -> float:
    """The wind whose fully developed Pierson-Moskowitz sea peaks at this period: U = 0.877 g T_p / (2 pi) (ours, from
    the peak constant of sim/scene.py)."""
    return PM_PEAK_CONSTANT * GRAVITY * float(peak_period_s) / (2.0 * math.pi)


def build_environment_fields(cond: dict) -> dict:
    """{wind_speed_m_s, rms_wave_height_m} for `envbuild.build(**...)` / an environment YAML from `conditions`, plus a
    `note` saying where they came from (fields that were not measured are left out, never defaulted)."""
    out, said = {}, []
    if cond.get("wind_speed_m_s") is not None:
        out["wind_speed_m_s"] = round(float(cond["wind_speed_m_s"]), 3)
        said.append(f"wind {out['wind_speed_m_s']:g} m/s (median of {cond.get('n_wind_speed_m_s')} values)")
    if cond.get("significant_wave_height_m") is not None:
        out["rms_wave_height_m"] = round(float(cond["significant_wave_height_m"]) / 4.0, 4)
        said.append(f"rms wave height {out['rms_wave_height_m']:g} m = H_s / 4 (H_s {cond['significant_wave_height_m']:g} m)")
    if cond.get("peak_period_s") is not None:
        said.append(f"peak period {cond['peak_period_s']:g} s (a fully developed sea of that peak: wind {fully_developed_wind_m_s(cond['peak_period_s']):.1f} m/s)")
    if cond.get("wind_height_note"):
        said.append(cond["wind_height_note"])
    out["note"] = f"{cond.get('source')}: " + "; ".join(said)
    return out
