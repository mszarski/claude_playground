#!/usr/bin/env python3
"""Wind and wave conditions of a site from public, no-account sources, as environment fields (sonar-z5oc).

Offline by default: reads a local NDBC standard meteorological text file or an Open-Meteo JSON response. With --live
it fetches from the hosts below (a generic client name, nothing else in the request) and caches the responses under
--cache; nothing fetched is committed. Writes {wind_speed_m_s, rms_wave_height_m, note} (gpusonar.metocean_feeds:
H_s / 4 for the rms height; NDBC's wind is at the buoy's anemometer height, said in the note).

Hosts --live needs (the session's network must allow them): www.ndbc.noaa.gov (--ndbc), api.open-meteo.com and
archive-api.open-meteo.com (--open-meteo wind, forecast and past), marine-api.open-meteo.com (--open-meteo waves).
Open-Meteo is free for non-commercial use only (CC BY 4.0 data); NDBC is US Government data.

Usage:
    tools/fetch_metocean.py --file 46026.txt --format ndbc --out site_conditions.yaml
    tools/fetch_metocean.py --ndbc 46026 --live --cache ~/.cache/gpusonar_metocean --out site.yaml
    tools/fetch_metocean.py --open-meteo 36.6 -122.1 --start 2026-11-01 --end 2026-11-02 --live --out site.yaml
"""

from __future__ import annotations

import argparse
import datetime as dt
import pathlib
import sys


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="fetch_metocean.py", description=__doc__.split("\n\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", nargs="+", help="local NDBC .txt or Open-Meteo .json file(s)")
    src.add_argument("--ndbc", help="NDBC station id (realtime2 standard meteorological file; needs --live)")
    src.add_argument("--open-meteo", nargs=2, type=float, metavar=("LAT", "LON"), help="Open-Meteo wind and waves at a point (needs --live)")
    p.add_argument("--format", choices=("ndbc", "open-meteo"), default=None, help="format of --file (default: by extension, .json is Open-Meteo)")
    p.add_argument("--start", default=None, help="UTC start date or time (ISO 8601) of the median window")
    p.add_argument("--end", default=None, help="UTC end date or time (ISO 8601)")
    p.add_argument("--archive", action="store_true", help="Open-Meteo: past wind from the archive API")
    p.add_argument("--live", action="store_true", help="allow network fetches (off by default)")
    p.add_argument("--cache", default=None, help="directory to cache fetched responses in")
    p.add_argument("--out", default=None, help="write the fields as YAML here (default: print)")
    args = p.parse_args(argv)

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
    import yaml

    from gpusonar import metocean_feeds as mf

    def when(text):
        if text is None:
            return None
        t = dt.datetime.fromisoformat(text)
        return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)

    series = []
    if args.file:
        for f in args.file:
            kind = args.format or ("open-meteo" if f.endswith(".json") else "ndbc")
            text = mf.fetch_text(f)
            series.append(mf.parse_open_meteo(text) if kind == "open-meteo" else mf.parse_ndbc_stdmet(text))
    elif args.ndbc:
        series.append(mf.parse_ndbc_stdmet(mf.fetch_text(mf.ndbc_url(args.ndbc), allow_network=args.live, cache_dir=args.cache)))
    else:
        lat, lon = args.open_meteo
        for url in (mf.open_meteo_wind_url(lat, lon, args.start, args.end, archive=args.archive), mf.open_meteo_waves_url(lat, lon, args.start, args.end)):
            series.append(mf.parse_open_meteo(mf.fetch_text(url, allow_network=args.live, cache_dir=args.cache)))
    merged = {}
    notes = []
    for s in series:
        c = mf.conditions(s, when(args.start), when(args.end))
        fields = mf.build_environment_fields(c)
        notes.append(fields.pop("note"))
        for k, v in fields.items():
            merged.setdefault(k, v)
    merged["note"] = " | ".join(notes)
    text = yaml.safe_dump(merged, sort_keys=False)
    if args.out:
        pathlib.Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
