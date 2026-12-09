#!/usr/bin/env python3
"""World Ocean Atlas 2023 sound-speed profiles for named sites or a point: the site "crawler" (sonar-pavk).

For each site of configs/sites.yaml (or --lat/--lon), each season (or --month) and down to the site's water depth (or
--max-depth), reads WOA23's climatological temperature (t_an) and salinity (s_an) of the nearest grid cell that is
ocean and has values to that depth (falling back to the next nearest and saying which), converts them to sound speed
(default: the tree's TEOS-10 75-term polynomial; --equation mackenzie, medwin or del_grosso for the tree's others), and writes

  <out>/environments/woa_<site>_<season>.yaml          an environment in the house format, header naming the source
  <out>/scenarios/flank_12km_woa_<site>_<season>.yaml  a flank_12km-style scene (sites with `scene: true`)

and prints, per profile: surface and bottom sound speed, mixed-layer depth, the gradient at the hull-array depth, and
the same for the illustrative environment it would replace (`compare_with`).

Network (host www.ncei.noaa.gov only): off unless --live. One request at a time, a generic client name, nothing else
in the request, retries with backoff. OPeNDAP point subset first (--access auto), else the season's CSV streamed once
for all sites (only the needed rows kept). Cache: extracted cells only, OUTSIDE the repository (--cache,
GPUSONAR_WOA_CACHE, default ~/.cache/gpusonar-woa); offline runs read it. An unreachable host is a clear refusal.

TERMS: NCEI says the data are "openly available to the public" and asks for acknowledgment. The owner ruled on
2026-12-08 that WOA23 is public domain (a US-government work) and the derived profiles may be committed with the
acknowledgment, which every written file carries. By default the output goes to an overlay outside the repository
(<cache>/overlay; use it with GPUSONAR_CONFIG_PATH=<out>); --into-repo writes the repository's configs/ (the derived
files only: never the cache). docs/OPEN_SOURCE.md, docs/tasks/WOA_SITE_PROFILES.md.

Adding a site: one line in configs/sites.yaml, then
    tools/woa_site_profile.py --site <name> --live

Examples:
    tools/woa_site_profile.py --list
    tools/woa_site_profile.py --all --live
    tools/woa_site_profile.py --site boston_mass_bay --season winter --live --out /tmp/woa_overlay
    tools/woa_site_profile.py --lat 36.6 --lon -122.1 --name monterey --water-depth 150 --month 8 --live
    GPUSONAR_CONFIG_PATH=~/.cache/gpusonar-woa/overlay python3 -c "from gpusonar.config import load_scenario_config as l; l('flank_12km_woa_boston_mass_bay_summer')"
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _parser():
    p = argparse.ArgumentParser(prog="woa_site_profile.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = p.add_mutually_exclusive_group()
    what.add_argument("--site", nargs="+", help="site name(s) of configs/sites.yaml")
    what.add_argument("--all", action="store_true", help="every site of configs/sites.yaml")
    what.add_argument("--lat", type=float, help="a point instead of a named site (with --lon, --water-depth, --name)")
    what.add_argument("--list", action="store_true", help="list the sites and exit")
    p.add_argument("--lon", type=float, help="longitude of the point (deg E)")
    p.add_argument("--name", default=None, help="name of the point (letters, digits, underscores)")
    p.add_argument("--water-depth", type=float, default=None, help="water depth at the point (m)")
    p.add_argument("--bottom", default=None, help="bottom of the point: a key of the sites table's bottoms (sand, mud, silt, gravel)")
    when = p.add_mutually_exclusive_group()
    when.add_argument("--season", choices=("summer", "winter", "spring", "autumn", "annual"), help="local season (default: the site's seasons)")
    when.add_argument("--month", type=int, help="month 1-12 (WOA monthly fields reach 1500 m)")
    p.add_argument("--max-depth", type=float, default=None, help="deepest depth wanted (m; default the water depth)")
    p.add_argument("--grid", choices=("0.25", "1.00"), default="0.25", help="WOA grid in degrees (default 0.25)")
    p.add_argument("--period", default="decav", help="WOA averaging period: decav (all decades, default), decav91C0 (1991-2020), ...")
    p.add_argument("--equation", choices=("teos10_poly", "mackenzie", "medwin", "del_grosso"), default="teos10_poly",
                   help="sound-speed equation of the tree (envbuild.sound_speed; default teos10_poly)")
    p.add_argument("--access", choices=("auto", "opendap", "csv"), default="auto", help="how to read NCEI (default auto: OPeNDAP, else CSV)")
    p.add_argument("--live", action="store_true", help="allow network requests to www.ncei.noaa.gov (else the cache only)")
    p.add_argument("--cache", default=None, help="cache directory outside the repository (default GPUSONAR_WOA_CACHE or ~/.cache/gpusonar-woa)")
    p.add_argument("--out", default=None, help="overlay root for environments/ and scenarios/ (default <cache>/overlay)")
    p.add_argument("--into-repo", action="store_true", help="write into the repository's configs/ (only once the data terms are cleared)")
    p.add_argument("--no-scenes", action="store_true", help="write environments only")
    p.add_argument("--no-twins", action="store_true", help="do not write the <shipped scene>_woa twins of analogue sites (`twin_season`)")
    p.add_argument("--sites", default=None, help="another sites table (default configs/sites.yaml)")
    p.add_argument("--json", default=None, help="also write the per-profile summary as JSON to this path")
    p.add_argument("--timeout", type=float, default=180.0, help="seconds per request (default 180)")
    return p


def _compare(name):
    """(label, summary) of the illustrative environment `name`, or (name, None) when this tree has none."""
    from gpusonar import environment, woa_profiles as w
    try:
        env = environment.load_named(name)
    except (FileNotFoundError, environment.EnvironmentError):
        return name, None
    prof = environment.profile_arrays(env)
    if prof is None:
        c = float(environment.resolve(env)["sound_speed"])
        return name, {"surface_m_s": round(c, 2), "bottom_m_s": round(c, 2), "mixed_layer_m": None, "gradient_at_hull_per_s": 0.0}
    z, c = [float(v) for v in prof[0]], [float(v) for v in prof[1]]
    return name, {"surface_m_s": round(c[0], 2), "bottom_m_s": round(c[-1], 2), "mixed_layer_m": None,
                  "gradient_at_hull_per_s": round(w.gradient_at(z, c), 4)}


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    sys.path.insert(0, str(ROOT / "python"))
    from gpusonar import woa_profiles as w

    try:
        table = w.load_sites(args.sites)
    except (w.WoaError, OSError, KeyError) as exc:
        print(f"woa_site_profile: the sites table: {exc}", file=sys.stderr)
        return 2
    sites, bottoms = table["sites"], table["bottoms"]
    if args.list:
        for s in sites.values():
            extra = f"analogue of {s['analogue_of']}" if s.get("analogue_of") else ("scene" if s.get("scene") else "")
            print(f"{s['name']:28s} {float(s['lat']):8.3f} {float(s['lon']):9.3f} {float(s['water_depth_m']):7.1f} m  "
                  f"{s.get('bottom') or '-':7s} {','.join(w.site_labels(s)):14s} {extra}")
        return 0
    if args.lat is not None:
        if args.lon is None or args.water_depth is None or not args.name:
            print("woa_site_profile: a point needs --lat, --lon, --water-depth and --name", file=sys.stderr)
            return 2
        chosen = [{"name": args.name, "title": args.name, "lat": args.lat, "lon": args.lon, "water_depth_m": args.water_depth,
                   "bottom": args.bottom, "seasons": ["summer", "winter"]}]
    elif args.all:
        chosen = list(sites.values())
    elif args.site:
        unknown = [n for n in args.site if n not in sites]
        if unknown:
            print(f"woa_site_profile: unknown site(s) {', '.join(unknown)}; known: {', '.join(sites)}", file=sys.stderr)
            return 2
        chosen = [sites[n] for n in args.site]
    else:
        print("woa_site_profile: name --site, --all, --lat or --list (see --help)", file=sys.stderr)
        return 2

    jobs = []
    for s in chosen:
        if args.month is not None:
            labels = [(f"m{args.month:02d}", None, args.month)]
        elif args.season:
            labels = [(args.season, None if args.season == "annual" else args.season, None)]
        else:
            labels = [(lab, None if lab == "annual" else lab, None) for lab in w.site_labels(s)]
        jobs += [(s, lab, season, month) for lab, season, month in labels]

    kw = dict(grid=args.grid, period=args.period, cache=args.cache, allow_network=args.live, access=args.access, timeout_s=args.timeout)
    try:
        out_root = w.REPO_ROOT / "configs" if (args.into_repo and args.out is None) else w.output_root(args.out, args.into_repo, args.cache)
        w.prefetch([(float(s["lat"]), float(s["lon"]), season, month) for s, _, season, month in jobs], **kw)
    except w.WoaUnavailable as exc:
        print(f"woa_site_profile: sorry, nothing written: {exc}", file=sys.stderr)
        return 3
    except w.WoaError as exc:
        print(f"woa_site_profile: {exc}", file=sys.stderr)
        return 2

    results, code = [], 0
    for s, lab, season, month in jobs:
        depth = float(s["water_depth_m"])
        try:
            prof = w.site_profile(float(s["lat"]), float(s["lon"]), water_depth_m=depth, season=season, month=month,
                                  max_depth_m=args.max_depth, equation=args.equation, **kw)
        except (w.WoaError, w.WoaUnavailable) as exc:
            print(f"woa_site_profile: {s['name']} {lab}: {exc}", file=sys.stderr)
            code = 2
            continue
        env = w.env_name(s["name"], lab)
        (out_root / "environments").mkdir(parents=True, exist_ok=True)
        (out_root / "environments" / f"{env}.yaml").write_text(w.environment_text(env, prof, site=s, bottoms=bottoms, label=lab), encoding="utf-8")
        written = [f"environments/{env}.yaml"]
        if s.get("scene") and not args.no_scenes and s.get("bottom") in bottoms:
            scene = w.scene_name(s["name"], lab)
            (out_root / "scenarios").mkdir(parents=True, exist_ok=True)
            (out_root / "scenarios" / f"{scene}.yaml").write_text(w.scene_text(scene, env, s, bottoms, lab), encoding="utf-8")
            written.append(f"scenarios/{scene}.yaml")
        if s.get("analogue_of") and s.get("twin_season") == lab and not args.no_twins:
            shipped = w.REPO_ROOT / "configs" / "scenarios" / f"{s['analogue_of']}.yaml"
            twin = f"{s['analogue_of']}_woa"
            (out_root / "scenarios").mkdir(parents=True, exist_ok=True)
            (out_root / "scenarios" / f"{twin}.yaml").write_text(
                w.twin_scene_text(shipped.read_text(encoding="utf-8"), s["analogue_of"], env, s, lab), encoding="utf-8")
            written.append(f"scenarios/{twin}.yaml")
        summ = w.summary(prof)
        cw = s.get("compare_with")
        names = [cw.get(lab), cw.get("annual")] if isinstance(cw, dict) else [cw]
        compared = [_compare(n) for n in dict.fromkeys(n for n in names if n)]
        cmp_name, cmp = compared[0] if compared else (None, None)
        results.append({"site": s["name"], "label": lab, "env": env, "written": written, "cell": prof["cell"], "distance_km": prof["distance_km"],
                        "fallback": prof["fallback"], "woa_time": prof["woa_time_text"], "summary": summ,
                        "compare_with": cmp_name, "compare": cmp,
                        "compared": {n: o for n, o in compared}})
        fb = f"  FALLBACK ({prof['fallback']['reason']})" if prof["fallback"] else ""
        print(f"{s['name']:24s} {lab:7s} cell {prof['cell']['lat']:8.3f} {prof['cell']['lon']:9.3f} ({prof['distance_km']:5.1f} km, WOA {prof['woa_time_text']}){fb}")
        print(f"    surface {summ['surface_m_s']:8.2f} m/s  bottom ({summ['bottom_depth_m']:g} m) {summ['bottom_m_s']:8.2f} m/s  "
              f"mixed layer {summ['mixed_layer_m']:6.1f} m  dc/dz at {summ['hull_depth_m']:g} m {summ['gradient_at_hull_per_s']:+.4f} 1/s")
        for name, other in compared:
            if other is None:
                print(f"    illustrative {name}: not in this tree")
            else:
                print(f"    illustrative {name}: surface {other['surface_m_s']:8.2f}  bottom {other['bottom_m_s']:8.2f}  "
                      f"dc/dz at 10 m {other['gradient_at_hull_per_s']:+.4f} 1/s")
    print(f"written under {out_root} (use: GPUSONAR_CONFIG_PATH={out_root})")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(results, indent=1), encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
