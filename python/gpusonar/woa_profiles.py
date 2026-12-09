"""World Ocean Atlas 2023 site profiles: fetch, cache, convert to sound speed, write an environment (sonar-pavk).

The "crawler" the owner asked for (2026-12-08: "include a crawler in this so we can add new sites later"). For a named
site of `configs/sites.yaml` (or a latitude/longitude), a season or month and a maximum depth it reads the WOA23
climatological temperature (`t_an`) and salinity (`s_an`) of the nearest valid grid cell from NOAA NCEI
(`www.ncei.noaa.gov`), converts them to sound speed with the tree's equations
(`envbuild.sound_speed`: the TEOS-10 75-term polynomial by default; Mackenzie 1981, Medwin 1975 or Del Grosso 1974 by option) and writes a
small environment file in the house format (`configs/environments/*.yaml`) whose header names the exact source.

Access, one request at a time, a generic client name and nothing else in the request:

- `opendap`: a point subset from NCEI's THREDDS OPeNDAP service (`OPENDAP_URL`, DAP2 ASCII). The path is
  `unconfirmed`: the service (`/thredds-ocean/`) did not answer from this machine on 2026-12-08 (NCEI notes a cloud
  migration on the WOA page), so this branch is tested only against a hand-written DAP2 ASCII reply.
- `csv`: the season's or month's gzipped CSV of the objectively analysed mean (`CSV_URL`, read on 2026-12-08 from the
  HTTPS data folder the WOA23 access page links). It is a whole global file (about 5-7 MB at 1 degree, 70-113 MB at
  0.25 degree): it is STREAMED once and only the rows of the candidate cells are kept; the file itself is never stored.
- `auto` (default): `opendap` once a process, then `csv` when it fails.

Cache: the extracted cell columns only, as small JSON files under a directory OUTSIDE the repository (`--cache`,
`GPUSONAR_WOA_CACHE`, default `~/.cache/gpusonar-woa`; a directory inside the repository is refused). Offline
(`allow_network=False`) everything is served from it, and a missing cell is a polite refusal naming what is missing.

Licence (docs/OPEN_SOURCE.md, sonar-pavk): the NCEI pages read on 2026-12-08 say the data are "openly available to the
public" and ask for acknowledgment; they do not themselves say "public domain" or speak of commercial redistribution.
The OWNER'S RULING of 2026-12-08: WOA23 is public domain (a US-government work) and the derived profiles may be
committed with the acknowledgment (`ACKNOWLEDGMENT`). The tool writes into an overlay directory by default
(`GPUSONAR_CONFIG_PATH`); `into_repo=True` writes the repository's `configs/`. Only the derived files are committed,
never the cache or a raw NCEI file.
"""

from __future__ import annotations

import datetime as dt
import gzip
import io
import json
import math
import os
import pathlib
import re
import time
import urllib.error
import urllib.request

import numpy as np

from .config import config_dir, load_yaml
from .envbuild import SOUND_SPEED_FORMULAS, sound_speed as formula_sound_speed
from .environment_feeds import haversine_distance_km

HOST = "www.ncei.noaa.gov"
CLIENT_NAME = "woa-profile-fetch/1.0"          # generic: nothing about the user or the project
PRODUCT = "World Ocean Atlas 2023 (WOA23), NOAA NCEI"
PRODUCT_CITATION = ("Reagan, J. R.; Boyer, T. P.; Garcia, H. E.; Locarnini, R. A.; Baranova, O. K.; Bouchard, C.; Cross, S. L.; "
                    "Mishonov, A. V.; Paver, C. R.; Seidov, D.; Wang, Z.; Dukhovskoy, D. (2024). World Ocean Atlas 2023. "
                    "NOAA National Centers for Environmental Information. Dataset: NCEI Accession 0270533")
PRODUCT_LICENCE = ("public domain, a US-government work: the OWNER'S RULING of 2026-12-08 (derived values may be committed with the "
                   "acknowledgment); what NCEI states literally (file attribute `license`, read 2026-12-08): \"These data are openly "
                   "available to the public. Please acknowledge the use of these data with the text given in the acknowledgment "
                   "attribute.\" (no such attribute was found in the file header read; the WOA page's citation is used)")
ACKNOWLEDGMENT = ("Contains data from the World Ocean Atlas 2023, NOAA National Centers for Environmental Information "
                  "(NCEI Accession 0270533); cited as NCEI asks on the WOA page")
CSV_URL = ("https://www.ncei.noaa.gov/data/oceans/woa/WOA23/DATA/{var}/csv/{period}/{grid}/"
           "woa23_{period}_{v}{tt:02d}an{gg}.csv.gz")
OPENDAP_URL = ("https://www.ncei.noaa.gov/thredds-ocean/dodsC/woa23/DATA/{var}/netcdf/{period}/{grid}/"
               "woa23_{period}_{v}{tt:02d}_{gg}.nc.ascii?{query}")
VARIABLES = {"t": "temperature", "s": "salinity"}
GRIDS = {"1.00": ("01", 1.0), "0.25": ("04", 0.25)}
PERIODS = ("decav", "decav91C0", "decav81B0", "decav71A0")   # all decades averaged; the 1991-2020 normals; ...
# WOA's own seasons (the file titles: "WINTER" = Jan-Mar, ...): northern-hemisphere names. A site's LOCAL season is mapped
# by its hemisphere (ours): south of the equator local summer is WOA's Jan-Mar field.
WOA_SEASONS = {"winter": 13, "spring": 14, "summer": 15, "autumn": 16}
SOUTH_SEASON = {"summer": "winter", "winter": "summer", "spring": "autumn", "autumn": "spring"}
# The 102 standard depths of WOA23's annual and seasonal fields (m), as the CSV header lists them (confirmed 2026-12-08).
# Monthly fields stop at 1500 m (their first 57 levels: `unconfirmed` until a monthly header is read; the CSV path reads
# the header of the file it streams and uses that).
STANDARD_DEPTHS_M = tuple([float(d) for d in range(0, 100, 5)] + [float(d) for d in range(100, 500, 25)]
                          + [float(d) for d in range(500, 2000, 50)] + [float(d) for d in range(2000, 5501, 100)])
FILL = 9.0e36
# The tree's sound-speed formulas (envbuild.sound_speed), named with their status as the tree states it.
EQUATION_TEXT = {
    "teos10_poly": "TEOS-10 75-term polynomial (Roquet et al. 2015, via secondary through GSW; envbuild.sound_speed -> environment_feeds.seawater_sound_speed)",
    "mackenzie": "Mackenzie (1981) (acoustics.sound_speed; envbuild.sound_speed)",
    "medwin": "Medwin (1975) as printed in Jackson and Richardson (2007) eq. (4.26) (via secondary; envbuild.medwin_sound_speed)",
    "del_grosso": "Del Grosso (1974) as printed in Jackson and Richardson (2007) eq. (B.5) (via secondary; envbuild.sound_speed, gauge pressure)",
}
HULL_DEPTH_M = 10.0                  # the depth flank_12km's array is at (platform z): where the gradient is reported
MLD_DELTA_T_C = 0.2                  # mixed-layer criterion: |T(z) - T(10 m)| > 0.2 deg C (as remembered from de Boyer
MLD_REFERENCE_M = 10.0               # Montegut et al. 2004, `unconfirmed`; the choice is ours)
DEFAULT_CACHE = pathlib.Path.home() / ".cache" / "gpusonar-woa"
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


class WoaUnavailable(RuntimeError):
    """The NCEI service could not be reached (or network use is off) and the cache does not hold what is needed."""


class WoaError(ValueError):
    """A request or reply that cannot be used (unknown site, no valid ocean cell, malformed reply)."""


# --- sites --------------------------------------------------------------------------------------------------------

def sites_path() -> pathlib.Path:
    return config_dir() / "sites.yaml"


def load_sites(path=None) -> dict:
    """{"sites": {name: {...}}, "bottoms": {...}} from configs/sites.yaml (or `path`)."""
    data = load_yaml(path or sites_path())
    sites = {}
    for row in data.get("sites") or []:
        name = row.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9_]+", name):
            raise WoaError(f"sites: {name!r}: a name of lower-case letters, digits and underscores")
        if name in sites:
            raise WoaError(f"sites: {name!r} is given twice")
        if not (-90.0 <= float(row["lat"]) <= 90.0 and -180.0 <= float(row["lon"]) <= 360.0):
            raise WoaError(f"sites: {name!r}: lat/lon out of range")
        if not float(row["water_depth_m"]) > 0.0:
            raise WoaError(f"sites: {name!r}: water_depth_m must be > 0")
        if row.get("bottom") is not None and row["bottom"] not in (data.get("bottoms") or {}):
            raise WoaError(f"sites: {name!r}: bottom {row['bottom']!r} is not in the table's bottoms")
        sites[name] = dict(row)
    return {"sites": sites, "bottoms": dict(data.get("bottoms") or {})}


def woa_time_index(season=None, month=None, lat: float = 0.0) -> int:
    """WOA's time index: 0 annual, 1-12 the months, 13-16 its seasons (Jan-Mar, Apr-Jun, Jul-Sep, Oct-Dec). `season` is
    the site's LOCAL season (a southern site's summer is WOA's Jan-Mar field)."""
    if month is not None and season is not None:
        raise WoaError("give a season or a month, not both")
    if month is not None:
        m = int(month)
        if not 1 <= m <= 12:
            raise WoaError(f"month {month!r}: 1 to 12")
        return m
    if season is None or season == "annual":
        return 0
    if season not in WOA_SEASONS:
        raise WoaError(f"season {season!r}: one of {', '.join(WOA_SEASONS)}, annual")
    return WOA_SEASONS[SOUTH_SEASON[season] if lat < 0.0 else season]


def describe_time(tt: int) -> str:
    if tt == 0:
        return "annual"
    if tt <= 12:
        return dt.date(2000, tt, 1).strftime("%B")
    return {13: "Jan-Mar", 14: "Apr-Jun", 15: "Jul-Sep", 16: "Oct-Dec"}[tt]


# --- grid ---------------------------------------------------------------------------------------------------------

def cell_index(lat: float, lon: float, grid: str) -> tuple:
    step = GRIDS[grid][1]
    lon = ((float(lon) + 180.0) % 360.0) - 180.0
    i = int(min(max(math.floor((float(lat) + 90.0) / step), 0), round(180.0 / step) - 1))
    j = int(math.floor((lon + 180.0) / step)) % int(round(360.0 / step))
    return i, j


def cell_centre(i: int, j: int, grid: str) -> tuple:
    step = GRIDS[grid][1]
    return round(-90.0 + step * (i + 0.5), 4), round(-180.0 + step * (j + 0.5), 4)


def candidate_cells(lat: float, lon: float, grid: str, radius_cells: int | None = None) -> list:
    """(i, j) of the cells around the point, nearest first (great-circle distance of the cell centres)."""
    k = radius_cells if radius_cells is not None else (2 if grid == "1.00" else 4)
    i0, j0 = cell_index(lat, lon, grid)
    n_lat, n_lon = int(round(180.0 / GRIDS[grid][1])), int(round(360.0 / GRIDS[grid][1]))
    cells = {(i, (j % n_lon)) for i in range(i0 - k, i0 + k + 1) for j in range(j0 - k, j0 + k + 1) if 0 <= i < n_lat}
    return sorted(cells, key=lambda c: (haversine_distance_km(lat, lon, *cell_centre(*c, grid)), c))


def _key(i: int, j: int) -> str:
    return f"{i},{j}"


# --- cache --------------------------------------------------------------------------------------------------------

def cache_dir(path=None) -> pathlib.Path:
    p = pathlib.Path(path or os.environ.get("GPUSONAR_WOA_CACHE") or DEFAULT_CACHE).expanduser().resolve()
    if p == REPO_ROOT or REPO_ROOT in p.parents:
        raise WoaError(f"the WOA cache {p} is inside the repository: downloaded data are never kept there; give a directory outside it")
    return p


def _cache_file(cache: pathlib.Path, var: str, period: str, grid: str, tt: int) -> pathlib.Path:
    return cache / "woa23" / period / grid / f"{var}{tt:02d}an.json"


def _read_cache(path: pathlib.Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"cells": {}}


def _write_cache(path: pathlib.Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


# --- network ------------------------------------------------------------------------------------------------------

_PAUSE_S = 1.0          # between requests (one at a time)
_LAST_REQUEST = [0.0]
_OPENDAP_FAILED: dict = {}


def _open(url: str, timeout_s: float, retries: int = 3, backoff_s: float = 2.0, opener=None):
    """One polite GET: a generic client name, nothing else; retries with backoff on transient failures."""
    opener = opener or urllib.request.urlopen
    last = None
    for attempt in range(max(1, retries)):
        wait = _PAUSE_S - (time.monotonic() - _LAST_REQUEST[0])
        if wait > 0:
            time.sleep(wait)
        _LAST_REQUEST[0] = time.monotonic()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": CLIENT_NAME})
            return opener(req, timeout=timeout_s)
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code not in (429, 500, 502, 503, 504):
                raise WoaUnavailable(f"{HOST} answered HTTP {exc.code} for {url}") from exc
        except (urllib.error.URLError, OSError) as exc:      # unreachable, refused, timed out
            last = exc
        if attempt + 1 < retries:
            time.sleep(backoff_s * (2 ** attempt))
    raise WoaUnavailable(f"{HOST} could not be reached ({last}); nothing was fetched")


def csv_url(var: str, period: str, grid: str, tt: int) -> str:
    return CSV_URL.format(var=VARIABLES[var], period=period, grid=grid, v=var, tt=tt, gg=GRIDS[grid][0])


def parse_csv_stream(lines, wanted: set) -> dict:
    """Rows of a WOA23 CSV (`#` header lines, then `lat,lon,v0,v1,...` per ocean cell down to its bottom) -> {"depths",
    "title", "rows": {(lat, lon) centre: [values]}} for the wanted centres only."""
    title, depths, rows = None, None, {}
    for raw in lines:
        line = raw.decode("ascii", "replace") if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if title is None:
                title = line.lstrip("#").strip()
            m = re.search(r"DEPTHS \(M\):(.*)$", line)
            if m:
                depths = [float(x) for x in m.group(1).split(",") if x.strip()]
            continue
        head = line.split(",", 2)
        if len(head) < 3:
            continue
        centre = (round(float(head[0]), 4), round(float(head[1]), 4))
        if centre in wanted:
            rows[centre] = [float(x) if x.strip() else float("nan") for x in head[2].split(",")]
    if depths is None:
        raise WoaError("the CSV carried no depth header (`... DEPTHS (M):0,5,...`): not a WOA23 CSV")
    return {"depths": depths, "title": title, "rows": rows}


def _fetch_csv(var, period, grid, tt, cells, timeout_s, opener=None) -> dict:
    url = csv_url(var, period, grid, tt)
    wanted = {cell_centre(i, j, grid): (i, j) for i, j in cells}
    with _open(url, timeout_s, opener=opener) as resp:
        modified = resp.headers.get("Last-Modified") if getattr(resp, "headers", None) is not None else None
        with gzip.GzipFile(fileobj=resp) as gz:
            parsed = parse_csv_stream(io.BufferedReader(gz), set(wanted))
    out = {}
    for centre, (i, j) in wanted.items():
        vals = parsed["rows"].get(centre)
        out[_key(i, j)] = None if vals is None else vals
    return {"depths": parsed["depths"], "title": parsed["title"], "url": url, "last_modified": modified, "cells": out, "access": "csv"}


def parse_dap2_ascii(text: str, var: str) -> dict:
    """A DAP2 ASCII reply to `<v>_an[t][z0:z1][i0:i1][j0:j1]` -> {"values": [nz, ni, nj] with NaN for fill, "depth",
    "lat", "lon"}. Strict: a reply of another shape is an error."""
    name = f"{var}_an"
    m = re.search(rf"^{name}\.{name}\[(\d+)\]\[(\d+)\]\[(\d+)\]\[(\d+)\]\s*$", text, re.M)
    if not m:
        raise WoaError(f"the OPeNDAP reply has no {name} array")
    shape = tuple(int(x) for x in m.groups())
    vals = np.full(shape, np.nan)
    for line in text[m.end():].splitlines():
        line = line.strip()
        if not line:
            continue
        r = re.match(r"^\[(\d+)\]\[(\d+)\]\[(\d+)\],(.*)$", line)
        if not r:
            break
        a, b, c = (int(x) for x in r.groups()[:3])
        row = [float(x) for x in r.group(4).split(",")]
        if len(row) != shape[3]:
            raise WoaError("the OPeNDAP reply's rows do not match its declared shape")
        vals[a, b, c, :] = row
    vals[np.abs(vals) >= FILL] = np.nan

    def axis(label):
        a = re.search(rf"^{name}\.{label}\[(\d+)\]\s*\n([^\n]*)", text, re.M)
        if not a:
            raise WoaError(f"the OPeNDAP reply has no {label} axis")
        return [float(x) for x in a.group(2).split(",")]
    return {"values": vals[0], "depth": axis("depth"), "lat": axis("lat"), "lon": axis("lon")}


def _fetch_opendap(var, period, grid, tt, cells, timeout_s, opener=None) -> dict:
    ii = [c[0] for c in cells]
    jj = [c[1] for c in cells]
    nz = len(STANDARD_DEPTHS_M) if tt == 0 or tt > 12 else 57
    query = f"{var}_an[0:1:0][0:1:{nz - 1}][{min(ii)}:1:{max(ii)}][{min(jj)}:1:{max(jj)}]"
    url = OPENDAP_URL.format(var=VARIABLES[var], period=period, grid=grid, v=var, tt=tt, gg=GRIDS[grid][0], query=query)
    if max(jj) - min(jj) > 2 * 8 + 1 or max(ii) - min(ii) > 2 * 8 + 1:
        raise WoaError("the cells asked for do not form one small box (or straddle the dateline): use access csv")
    with _open(url, timeout_s, retries=1, opener=opener) as resp:
        text = resp.read().decode("ascii", "replace")
    got = parse_dap2_ascii(text, var)
    out = {}
    for i, j in cells:
        lat_c, lon_c = cell_centre(i, j, grid)
        a, b = i - min(ii), j - min(jj)
        if abs(got["lat"][a] - lat_c) > 1e-3 or abs(got["lon"][b] - lon_c) > 1e-3:
            raise WoaError("the OPeNDAP reply's cell centres are not the ones asked for")
        col = got["values"][:, a, b]
        if not np.isfinite(col).any():
            out[_key(i, j)] = None
        else:
            last = int(np.max(np.nonzero(np.isfinite(col))[0]))
            out[_key(i, j)] = [float(v) for v in col[:last + 1]]
    return {"depths": got["depth"], "title": f"{var}_an via OPeNDAP", "url": url.split("?")[0], "last_modified": None, "cells": out, "access": "opendap"}


def ensure_cells(var: str, period: str, grid: str, tt: int, groups, *, cache=None, allow_network: bool = False,
                 access: str = "auto", timeout_s: float = 120.0, opener=None) -> dict:
    """The cache entry of one field holding every cell of `groups` (a list of cell lists, one per site). Missing cells are
    fetched together: by OPeNDAP one small box per group, or by ONE streamed pass over the CSV for all of them."""
    if access not in ("auto", "opendap", "csv"):
        raise WoaError(f"access {access!r}: one of auto, opendap, csv")
    groups = [list(g) for g in groups]
    path = _cache_file(cache_dir(cache), var, period, grid, tt)
    data = _read_cache(path)
    missing = sorted({c for g in groups for c in g if _key(*c) not in data["cells"]})
    if not missing:
        return data
    if not allow_network:
        raise WoaUnavailable(f"{len(missing)} cell(s) of {var}{tt:02d} ({period}, {grid} deg) are not in the cache {path.parent}; "
                             f"network use is off (pass --live to fetch from {HOST})")
    got = None
    if access in ("auto", "opendap") and not _OPENDAP_FAILED.get(HOST):
        try:
            parts = [_fetch_opendap(var, period, grid, tt, sorted(set(g)), min(timeout_s, 20.0), opener=opener)
                     for g in groups if any(_key(*c) not in data["cells"] for c in g)]
            got = dict(parts[0])
            got["cells"] = {k: v for part in parts for k, v in part["cells"].items()}
        except (WoaUnavailable, WoaError) as exc:
            if access == "opendap":
                raise
            _OPENDAP_FAILED[HOST] = str(exc)
    if got is None:
        got = _fetch_csv(var, period, grid, tt, missing, timeout_s, opener=opener)
    if data.get("depths") and got["depths"][:len(data["depths"])] != data["depths"][:len(got["depths"])]:
        raise WoaError(f"{path}: the cached depth levels differ from the service's")
    data["cells"].update(got["cells"])
    data.update({k: got[k] for k in ("depths", "title", "url", "last_modified", "access")})
    data["accessed"] = dt.date.today().isoformat()
    _write_cache(path, data)
    return data


def prefetch(requests, *, grid: str = "0.25", period: str = "decav", cache=None, allow_network: bool = False,
             access: str = "auto", radius_cells: int | None = None, timeout_s: float = 120.0, opener=None) -> None:
    """Fill the cache for many (lat, lon, season, month) requests with one fetch per field (polite: a CSV is streamed
    once for every site that needs it)."""
    by_time: dict = {}
    for lat, lon, season, month in requests:
        by_time.setdefault(woa_time_index(season, month, lat), []).append(candidate_cells(lat, lon, grid, radius_cells))
    for tt, groups in sorted(by_time.items()):
        for var in ("t", "s"):
            ensure_cells(var, period, grid, tt, groups, cache=cache, allow_network=allow_network, access=access,
                         timeout_s=timeout_s, opener=opener)


# --- the profile --------------------------------------------------------------------------------------------------

def _valid_to(col, depths) -> float:
    vals = np.asarray(col if col is not None else [], dtype=float)
    ok = np.isfinite(vals)
    if not ok.any():
        return -1.0
    n = int(np.argmin(ok)) if not ok.all() else len(vals)       # the first gap ends the usable column
    return float(depths[n - 1]) if n > 0 else -1.0


def site_profile(lat: float, lon: float, *, water_depth_m: float, season=None, month=None, max_depth_m: float | None = None,
                 grid: str = "0.25", period: str = "decav", equation: str = "teos10_poly", cache=None,
                 allow_network: bool = False, access: str = "auto", radius_cells: int | None = None, timeout_s: float = 120.0,
                 opener=None) -> dict:
    """The WOA23 temperature and salinity of the nearest cell that is ocean and has values at every standard level down
    to min(max_depth_m, water_depth_m), as a profile reaching that depth, with the sound speed of `equation`."""
    if grid not in GRIDS:
        raise WoaError(f"grid {grid!r}: one of {', '.join(GRIDS)}")
    if period not in PERIODS:
        raise WoaError(f"period {period!r}: one of {', '.join(PERIODS)}")
    if equation not in SOUND_SPEED_FORMULAS:
        raise WoaError(f"equation {equation!r}: one of {', '.join(SOUND_SPEED_FORMULAS)}")
    tt = woa_time_index(season, month, lat)
    need = float(min(max_depth_m, water_depth_m) if max_depth_m is not None else water_depth_m)
    cells = candidate_cells(lat, lon, grid, radius_cells)
    kw = dict(cache=cache, allow_network=allow_network, access=access, timeout_s=timeout_s, opener=opener)
    tdat = ensure_cells("t", period, grid, tt, [cells], **kw)
    sdat = ensure_cells("s", period, grid, tt, [cells], **kw)
    depths = [float(d) for d in tdat["depths"]]
    if need > depths[-1] + 1e-9:
        raise WoaError(f"{need:g} m is deeper than the field's deepest level ({depths[-1]:g} m; monthly fields stop at 1500 m)")
    levels_needed = [d for d in depths if d <= need + 1e-9]
    chosen, rejected = None, []
    for c in cells:
        tc, sc = tdat["cells"].get(_key(*c)), sdat["cells"].get(_key(*c))
        if tc is None or sc is None:
            rejected.append((c, "land (no WOA value)"))
            continue
        reach = min(_valid_to(tc, depths), _valid_to(sc, depths))
        if reach < levels_needed[-1]:
            rejected.append((c, f"values only to {reach:g} m (needs {levels_needed[-1]:g} m)"))
            continue
        chosen = c
        break
    if chosen is None:
        raise WoaError(f"no ocean cell within {len(cells)} candidates of ({lat:g}, {lon:g}) has values to {need:g} m; "
                       f"widen the search (radius_cells) or ask for less depth")
    tc = np.asarray(tdat["cells"][_key(*chosen)], dtype=float)
    sc = np.asarray(sdat["cells"][_key(*chosen)], dtype=float)
    n = len(levels_needed)
    z = list(depths[:n])
    t = list(tc[:n])
    s = list(sc[:n])
    bottom_note = "the deepest knot is a WOA standard level"
    if need > z[-1] + 1e-9:
        nxt = n if n < min(len(tc), len(sc)) and np.isfinite(tc[n]) and np.isfinite(sc[n]) else None
        if nxt is not None:
            w = (need - depths[n - 1]) / (depths[n] - depths[n - 1])
            t.append(float(tc[n - 1] + w * (tc[n] - tc[n - 1])))
            s.append(float(sc[n - 1] + w * (sc[n] - sc[n - 1])))
            bottom_note = f"the knot at {need:g} m is interpolated in T and S between the standard levels {depths[n - 1]:g} and {depths[n]:g} m (ours)"
        else:
            t.append(float(tc[n - 1]))
            s.append(float(sc[n - 1]))
            bottom_note = f"the knot at {need:g} m holds the T and S of the deepest WOA level ({depths[n - 1]:g} m) (ours)"
        z.append(need)
    clat, clon = cell_centre(*chosen, grid)
    c = np.asarray(formula_sound_speed(np.asarray(t), np.asarray(s), np.asarray(z), equation, lat_deg=clat), dtype=float)
    nearest = cells[0]
    return {
        "depth_m": [float(v) for v in z], "temperature_c": [float(v) for v in t], "salinity_psu": [float(v) for v in s],
        "speed_m_s": [float(v) for v in c],
        "lat": float(lat), "lon": float(lon), "cell": {"lat": clat, "lon": clon, "index": list(chosen)},
        "nearest_cell": {"lat": cell_centre(*nearest, grid)[0], "lon": cell_centre(*nearest, grid)[1]},
        "fallback": None if chosen == nearest else {
            "reason": dict((cell_centre(*k, grid), r) for k, r in rejected).get(cell_centre(*nearest, grid), "not valid"),
            "distance_km": round(haversine_distance_km(lat, lon, clat, clon), 1)},
        "distance_km": round(haversine_distance_km(lat, lon, clat, clon), 1),
        "woa_time": tt, "woa_time_text": describe_time(tt), "season": season, "month": month,
        "grid": grid, "period": period, "equation": equation, "bottom_note": bottom_note,
        "source": {"product": PRODUCT, "fields": "t_an (in situ temperature, deg C), s_an (practical salinity): objectively analysed means",
                   "titles": [tdat.get("title"), sdat.get("title")], "urls": [tdat.get("url"), sdat.get("url")],
                   "access": tdat.get("access"), "accessed": tdat.get("accessed"), "last_modified": tdat.get("last_modified"),
                   "licence": PRODUCT_LICENCE, "citation": PRODUCT_CITATION, "status": "confirmed"},
    }


# --- what the profile says ----------------------------------------------------------------------------------------

def _interp(z, v, at):
    return float(np.interp(float(at), np.asarray(z, float), np.asarray(v, float)))


def mixed_layer_depth(z, t, reference_m: float = MLD_REFERENCE_M, delta_c: float = MLD_DELTA_T_C) -> float:
    """Shallowest depth below `reference_m` where |T - T(reference)| exceeds `delta_c` (linear between knots); the
    deepest knot when it never does (mixed to the bottom)."""
    z = np.asarray(z, float)
    t = np.asarray(t, float)
    t_ref = _interp(z, t, reference_m)
    grid = np.arange(reference_m, z[-1] + 0.25, 0.25)
    dev = np.abs(np.interp(grid, z, t) - t_ref)
    hit = np.nonzero(dev > delta_c)[0]
    return float(grid[hit[0]]) if hit.size else float(z[-1])


def gradient_at(z, c, at: float = HULL_DEPTH_M, half_window_m: float = 5.0) -> float:
    """dc/dz (1/s: m/s per m, positive = speed rising with depth) over +-half_window_m about `at` (ours)."""
    lo, hi = max(float(at) - half_window_m, float(z[0])), min(float(at) + half_window_m, float(z[-1]))
    return (_interp(z, c, hi) - _interp(z, c, lo)) / (hi - lo)


def summary(prof: dict, hull_depth_m: float = HULL_DEPTH_M) -> dict:
    z, c, t = prof["depth_m"], prof["speed_m_s"], prof["temperature_c"]
    return {"surface_m_s": round(c[0], 2), "bottom_m_s": round(c[-1], 2), "bottom_depth_m": z[-1],
            "mixed_layer_m": round(mixed_layer_depth(z, t), 1), "hull_depth_m": hull_depth_m,
            "gradient_at_hull_per_s": round(gradient_at(z, c, hull_depth_m), 4),
            "min_m_s": round(min(c), 2), "max_m_s": round(max(c), 2)}


# --- writing ------------------------------------------------------------------------------------------------------

def env_name(site: str, label: str) -> str:
    return f"woa_{site}_{label}"


def scene_name(site: str, label: str) -> str:
    return f"flank_12km_woa_{site}_{label}"


def _fmt(vals, nd=2) -> str:
    return "[" + ", ".join(f"{float(v):.{nd}f}" for v in vals) + "]"


def environment_text(name: str, prof: dict, *, site: dict | None = None, bottoms: dict | None = None, label: str = "") -> str:
    """The environment file (configs/environments layout): profile, water depth, the site's illustrative bottom, and a
    header naming the exact source. T and S are listed in the header (the schema has no field for them)."""
    src = prof["source"]
    site = site or {}
    eq = EQUATION_TEXT[prof["equation"]]
    fb = prof["fallback"]
    lines = [
        f"# {site.get('title') or name}: WOA23 climatological water, {label or prof['woa_time_text']} (WOA field {prof['woa_time']:02d}, {prof['woa_time_text']}).",
        f"# Written by tools/woa_site_profile.py (sonar-pavk); do not edit by hand: rerun the tool.",
        f"# SOURCE (status: confirmed, read from the service): {src['product']}; fields {src['fields']}.",
        f"#   grid {prof['grid']} degree, averaging period {prof['period']}, WOA time index {prof['woa_time']:02d} ({prof['woa_time_text']}).",
        f"#   titles: {src['titles'][0]} | {src['titles'][1]}",
        f"#   cell centre {prof['cell']['lat']:.4f}, {prof['cell']['lon']:.4f} ({prof['distance_km']:g} km from the asked point {prof['lat']:g}, {prof['lon']:g}).",
    ]
    if fb:
        lines.append(f"#   FALLBACK: the nearest cell ({prof['nearest_cell']['lat']:.4f}, {prof['nearest_cell']['lon']:.4f}) was not used: {fb['reason']}.")
    lines += [
        f"#   access {src['access']} on {src['accessed']}; URL pattern {CSV_URL if src['access'] == 'csv' else OPENDAP_URL}",
        f"#   (this field: {src['urls'][0]}).",
        f"#   Citation: {src['citation']}.",
        f"#   Terms: {src['licence']}.",
        f"#   Acknowledgment: {ACKNOWLEDGMENT}.",
        f"# Sound speed: {eq} (ours: the conversion). {prof['bottom_note'][0].upper() + prof['bottom_note'][1:]}.",
        "# OURS / ILLUSTRATIVE: the site's position, water depth and bottom (configs/sites.yaml); temperature_c / salinity_psu",
        f"# below are WOA's at {HULL_DEPTH_M:g} m and give absorption only; geometry uses the profile. WOA has no bottom type.",
        "# depth_m, temperature_c, salinity_psu, speed_m_s (WOA T and S, confirmed; speed ours):",
    ]
    for z, t, s, c in zip(prof["depth_m"], prof["temperature_c"], prof["salinity_psu"], prof["speed_m_s"]):
        lines.append(f"#   {z:7.1f} {t:8.3f} {s:8.3f} {c:9.2f}")
    t_h = _interp(prof["depth_m"], prof["temperature_c"], HULL_DEPTH_M)
    s_h = _interp(prof["depth_m"], prof["salinity_psu"], HULL_DEPTH_M)
    lines += [
        f"name: {name}",
        f"title: \"{(site.get('title') or name)}, WOA23 {label or prof['woa_time_text']} ({prof['woa_time_text']})\"",
        f"water_depth_m: {float(prof['depth_m'][-1]):.1f}",
    ]
    bottom = (bottoms or {}).get(site.get("bottom")) if site.get("bottom") else None
    if bottom:
        b = bottom["bottom"]
        lines.append(f"bottom: {{speed: {float(b['speed']):.1f}, density: {float(b['density']):.1f}, attenuation: {float(b['attenuation']):.1f}}}"
                     f"      # {site['bottom']} (illustrative, ours)")
        lines.append(f"bottom_scattering: {{model: lambert, mu_db: {float(bottom['mu_db']):.1f}}}      # illustrative, ours")
    lines += [
        f"profile: {{depth_m: {_fmt(prof['depth_m'], 1)}, speed_m_s: {_fmt(prof['speed_m_s'], 2)}}}",
        f"temperature_c: {t_h:.2f}",
        f"salinity_psu: {s_h:.2f}",
        "wind_speed_m_s: 5.0",
        "shipping: 0.5",
        "illustrative: true",
        f"note: \"water column: WOA23 {prof['grid']} deg {prof['period']} field {prof['woa_time']:02d}, cell {prof['cell']['lat']:.4f} {prof['cell']['lon']:.4f}, "
        f"read {src['accessed']} (confirmed); depth and bottom ours\"",
    ]
    return "\n".join(lines) + "\n"


def scene_text(scene: str, env: str, site: dict, bottoms: dict, label: str) -> str:
    """A flank_12km-style scene (same array, platform, ship, range, window, pings, seed) at the site."""
    depth = float(site["water_depth_m"])
    mu = float(bottoms[site["bottom"]]["mu_db"])
    depth_step = 2.0 if depth <= 200.0 else 4.0
    return f"""# flank_12km at a real place: {site.get('title') or site['name']}, {label}, WOA23 climatological water (sonar-pavk).
# Written by tools/woa_site_profile.py; the water is configs/environments/{env}.yaml (its header names the source).
# Same array, platform, ship, range, window, pings, noise and seed as flank_12km. The water depth ({depth:g} m) and the
# bottom ({site['bottom']}: textbook values, Lambert {mu:g} dB) are OURS / illustrative: WOA gives neither. Eigenrays from
# our own tracer (paths: own). depth_step {depth_step:g} m (ours: 2 m to 200 m of water, 4 m deeper).
name: {scene}
sonar: flank_long_range
fidelity: eigenray
sonar_overrides:
  receive: {{kind: baseband, sample_rate: 8.0e+3, window: {{range: [11300.0, 12700.0]}}}}
environment: {{base: {env}, absorption: ainslie_mccolm, water_depth_known: false}}
propagation:
  paths: own
  max_range: 13200.0
  range_step: 40.0
  depth_step: {depth_step:.1f}
  max_arrivals_cap: 128   # converged: at the 64 default up to 9 % of the ship's arrival energy was cut at some sites (sonar-h8wx)
  wind_speed: 0.0          # a flat surface for the eigenrays: see environment_overrides
platform: {{position: [0, 0, 10.0], rpy: [0, 0, 0], velocity: [1.5, 0, 0]}}
pings: {{count: 6, interval: 19.9}}
scene:
  - type: points
    label: ship
    positions: [[740.0, 12000.0, 4.0], [770.0, 12000.0, 4.0], [800.0, 12000.0, 4.0], [830.0, 12000.0, 4.0], [860.0, 12000.0, 4.0]]
    target_strength_db: 18.0
    velocity: [-6.0, 0.0, 0.0]
reverberation:
  - {{mu_db: {mu:.1f}}}
  - {{model: chapman_harris}}
receiver:
  adc: false
  ambient_noise: {{model: wenz}}        # wind and shipping: the environment's
seed: 51
environment_overrides:
  propagation.wind_speed: "the eigenrays reflect from a FLAT surface although the site has wind (surface reverberation and noise use it), as in flank_12km"
"""


def output_root(out=None, into_repo: bool = False, cache=None) -> pathlib.Path:
    """Where environments/ and scenarios/ are written: an overlay tree (use it with GPUSONAR_CONFIG_PATH). The
    repository's configs/ only with `into_repo` (the owner cleared the terms on 2026-12-08)."""
    root = pathlib.Path(out).expanduser().resolve() if out else cache_dir(cache) / "overlay"
    inside = root == REPO_ROOT or REPO_ROOT in root.parents
    if inside and not into_repo:
        raise WoaError(f"{root} is inside the repository: pass --into-repo to write the repository's files on purpose "
                       "(the derived profiles only; docs/OPEN_SOURCE.md, sonar-pavk)")
    return root


def site_labels(site: dict) -> list:
    """The seasons (or 'annual') a site is fetched for."""
    return list(site.get("seasons") or ["summer", "winter"])


def twin_scene_text(shipped_text: str, shipped_name: str, env: str, site: dict, label: str) -> str:
    """A shipped site scene with its environment replaced by the WOA analogue's (`env`): every other line as shipped."""
    out, replaced = [], False
    header = [f"# {shipped_name} with the water of a real place: {site.get('title') or site['name']}, {label}, WOA23 climatological",
              f"# profile (configs/environments/{env}.yaml, whose header names the source). The analogue choice is OURS (configs/sites.yaml).",
              f"# Every other line is {shipped_name}'s. Water depth {float(site['water_depth_m']):g} m and the bed are the analogue site's (the",
              "# bed: the shipped scene's textbook values). Written by tools/woa_site_profile.py (twin_season; sonar-pavk). The shipped header:"]
    for line in shipped_text.splitlines():
        if line.startswith("name: "):
            line = f"name: {shipped_name}_woa"
        elif line.startswith("environment: "):
            line = f"environment: {{base: {env}, absorption: ainslie_mccolm, water_depth_known: false}}"
            replaced = True
        out.append(line)
    if not replaced:
        raise WoaError(f"{shipped_name}: no one-line `environment:` to replace")
    return "\n".join(header + out) + "\n"
