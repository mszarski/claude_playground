"""Wind and wave feeds: public, no-account sources, read into the inputs the suite already takes (opt-in; sonar-z5oc).

Offline by default, as `environment_feeds` (D-299 to D-303): every parser reads text or a local file; a URL is fetched
only with `allow_network=True` (`tools/fetch_metocean.py --live`), with a generic client name and nothing about the
user or the project in the request, and cached on disk by the URL's hash. Downloaded data is never committed. The
parsers are tested offline against small synthetic files written by hand in the served format
(tests/python/test_metocean_feeds.py; never a copy of fetched data).

Run live once (2026-12-04, sonar-7gmg; one public buoy and one open-ocean point, nothing of the project's): the NDBC
fetcher read a realtime2 file end to end; every Open-Meteo request was refused with HTTP 429 ("Daily API request limit
exceeded", the free tier's 10000 a day counted for the shared outgoing address), so the Open-Meteo parser has still not
read a live response (`unconfirmed`).

Licences (what a user of this module must know):

  NDBC        US federal government data (NOAA). Public domain: unconfirmed here (the disclaimer link on
              www.ndbc.noaa.gov redirects to www.nws.noaa.gov, which this session cannot reach). NDBC asks users to keep
              retrievals "to a minimal level" (its realtime data access page, read 2026-12-04): cache responses.
  Open-Meteo  OPT-IN and NOT FOR COMMERCIAL USE on the free API: the free API is for non-commercial use; a commercial
              user needs Open-Meteo's paid API plan or another source. Data CC BY 4.0 with attribution. Both as
              remembered from Open-Meteo's terms and pricing pages, which are on open-meteo.com, a host this session
              cannot reach: unconfirmed. The module warns once a process (`OpenMeteoTermsWarning`) whenever an Open-Meteo
              URL is built or a response read.

Sources (the formats were written from the services' public descriptions, not from anyone's code):

  NOAA NDBC "realtime2" standard meteorological files   https://www.ndbc.noaa.gov/data/realtime2/<STATION>.txt
      two header lines ("#YY MM DD hh mm WDIR WSPD GST WVHT DPD APD MWD PRES ATMP WTMP DEWP VIS PTDY TIDE" and the
      units line), then one row per observation, newest first, "MM" for missing, times in UTC, the last 45 days.
      Confirmed 2026-12-04: the header and units lines as above in NDBC's measurement descriptions page
      (www.ndbc.noaa.gov/faq/measdes.shtml) and in a live file; "MM" for missing in realtime files; WSPD an 8-minute
      average on buoys, at the anemometer's height (the page's WSPD10 / WSPD20 are the derived 10 m and 20 m winds, in
      another file); the realtime2 directory holding the last 45 days (faq/rt_data_access.shtml). Served as
      text/plain; charset=ISO-8859-1 (decoded with the charset the server declares). Columns are found by name, so an
      added or reordered column does not break the reader. A station with no realtime2 file answers 404 (`FeedError`).
      No height correction is applied to WSPD (`wind_height_note`). Drifting-buoy files (".drift", "hhmm" in one
      column, LAT and LON) and historical files (9s for missing, older column names) are not read.
  Open-Meteo JSON APIs  hosts: api.open-meteo.com (forecast wind), archive-api.open-meteo.com (past wind),
      marine-api.open-meteo.com (waves). Response {"hourly": {"time": [...], "<variable>": [...]}, "hourly_units": {...}};
      an error is {"error": true, "reason": "..."} (seen live, HTTP 429), refused with its reason.
      Variables asked: wind_speed_10m (with wind_speed_unit=ms), wave_height (significant, m), wave_peak_period (s).
      Unconfirmed: the variable names, as remembered from their documentation (no live response was read).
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
import urllib.error
import urllib.parse
import urllib.request
import warnings

import numpy as np

CLIENT_NAME = "gpusonar-metocean/1.0"           # generic: nothing about the user or the project
NDBC_HOST = "www.ndbc.noaa.gov"
OPEN_METEO_HOSTS = {"wind": "api.open-meteo.com", "wind_archive": "archive-api.open-meteo.com", "waves": "marine-api.open-meteo.com"}
HOSTS = (NDBC_HOST, *OPEN_METEO_HOSTS.values())
PM_PEAK_CONSTANT = 0.877                        # omega_p = 0.877 g / U (sim/scene.py wave_components)
GRAVITY = 9.81
wind_height_note = "NDBC WSPD is measured at the buoy's anemometer height (not stated in the file), not at 10 m; no height correction is applied"
OPEN_METEO_TERMS = ("Open-Meteo's free API is for non-commercial use only: a commercial user needs Open-Meteo's paid API plan "
                    "or another source (NDBC buoy files are US government data). Data CC BY 4.0, attribute Open-Meteo. "
                    "Terms as remembered, not verified here (unconfirmed); check open-meteo.com before use.")


class FeedError(RuntimeError):
    """A feed's host refused or failed a request (the HTTP status and the host's own reason, in one line)."""


class OpenMeteoTermsWarning(UserWarning):
    """Open-Meteo's free API is for non-commercial use (given once a process)."""


_open_meteo_terms_warned = False


def warn_open_meteo_terms() -> None:
    """Warn once a process that Open-Meteo's free API is for non-commercial use (`OPEN_METEO_TERMS`)."""
    global _open_meteo_terms_warned
    if not _open_meteo_terms_warned:
        _open_meteo_terms_warned = True
        warnings.warn(OPEN_METEO_TERMS, OpenMeteoTermsWarning, stacklevel=3)


# --- fetching (opt-in) -----------------------------------------------------------------------------------------

def ndbc_url(station: str) -> str:
    s = str(station).strip().upper()
    if not s.isalnum():
        raise ValueError(f"NDBC station {station!r}: letters and digits only")
    return f"https://{NDBC_HOST}/data/realtime2/{s}.txt"


def _dates(start, end):
    return [(d if isinstance(d, str) else d.isoformat())[:10] for d in (start, end)]


def open_meteo_wind_url(lat: float, lon: float, start=None, end=None, archive: bool = False) -> str:
    """Hourly 10 m wind in m/s: the forecast API, or the archive API (`archive=True`, past dates). Warns once about the terms."""
    warn_open_meteo_terms()
    q = {"latitude": f"{float(lat):.4f}", "longitude": f"{float(lon):.4f}", "hourly": "wind_speed_10m", "wind_speed_unit": "ms", "timezone": "GMT"}
    if start is not None:
        q["start_date"], q["end_date"] = _dates(start, end or start)
    host = OPEN_METEO_HOSTS["wind_archive" if archive else "wind"]
    return f"https://{host}/v1/{'archive' if archive else 'forecast'}?" + urllib.parse.urlencode(q)


def open_meteo_waves_url(lat: float, lon: float, start=None, end=None) -> str:
    """Hourly significant wave height (m) and peak period (s). Warns once about the terms."""
    warn_open_meteo_terms()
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
    path = urllib.parse.urlparse(s).path
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:          # noqa: S310 (host checked above)
            text = decode_body(resp.read(), resp.headers.get_content_charset())
    except urllib.error.HTTPError as e:
        raise FeedError(f"{host} answered HTTP {e.code} for {path}: {_refusal_reason(e, host)}") from None
    except urllib.error.URLError as e:
        raise FeedError(f"{host} could not be reached for {path}: {e.reason}") from None
    if cached is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(text, encoding="utf-8")
    return text


def decode_body(body: bytes, charset) -> str:
    """A response body as text: in the charset the server declared (NDBC: ISO-8859-1), else UTF-8, else Latin-1."""
    for enc in ([charset] if charset else []) + ["utf-8"]:
        try:
            return body.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue
    return body.decode("latin-1")


def _refusal_reason(err, host: str) -> str:
    try:
        body = decode_body(err.read() or b"", None)
    except Exception:                                                              # noqa: BLE001 (a reason is best effort)
        body = ""
    try:
        reason = json.loads(body).get("reason")
    except (ValueError, AttributeError):
        reason = None
    if reason:
        return str(reason)
    if host == NDBC_HOST and err.code == 404:
        return "the station has no realtime2 standard meteorological file (not reporting now, or not a met station)"
    return str(getattr(err, "reason", "") or "no reason given")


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
    warn_open_meteo_terms()
    data = json.loads(text_or_mapping) if isinstance(text_or_mapping, str) else dict(text_or_mapping)
    if data.get("error"):
        raise ValueError(f"Open-Meteo refused the request: {data.get('reason', 'no reason given')}")
    hourly, units = data.get("hourly"), data.get("hourly_units") or {}
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise ValueError("not an Open-Meteo hourly response: no hourly.time")
    out = {"time": [dt.datetime.fromisoformat(t).replace(tzinfo=dt.timezone.utc) for t in hourly["time"]], "units": dict(units)}
    for name, key, unit in (("wind_speed_10m", "wind_speed_m_s", "m/s"), ("wave_height", "significant_wave_height_m", "m"),
                            ("wave_peak_period", "peak_period_s", "s")):
        if name in hourly:
            if all(v is None for v in hourly[name]):      # a variable the grid cell's model does not carry comes back all
                continue                                  # null with the unit 'undefined' (seen live 2026-12-05): absent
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
    if keep.any():
        kept = [x for x, k in zip(series["time"], keep) if k]
        out["first_time"], out["last_time"] = min(kept).isoformat(), max(kept).isoformat()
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


def _short(iso: str) -> str:
    return dt.datetime.fromisoformat(iso).astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def build_environment_fields(cond: dict) -> dict:
    """{wind_speed_m_s, rms_wave_height_m} for `envbuild.build(**...)` / an environment YAML from `conditions`, plus a
    `note` saying where they came from (fields that were not measured are left out, never defaulted)."""
    out, said = {}, []
    if cond.get("first_time"):
        said.append(f"medians over {_short(cond['first_time'])} to {_short(cond['last_time'])}")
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
