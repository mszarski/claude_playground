#!/usr/bin/env python3
"""Build a gpusonar sound-speed profile, site environment YAML, and 2-D bathymetry grid from
World Ocean Atlas 2023 (`WOA23`), `Argo`/`CMEMS` CTD casts, live multi-ping vehicle dive bins
(`cast_anchor_local`), `GEBCO` bathymetry, and `CRUST1.0` basement files.

Offline by default: local NetCDF4/HDF5, CSV, JSON, YAML, and ASCII `CRUST1.0` / `GEBCO` files are
read without network access; pass `--live` explicitly to allow HTTP/ERDDAP URLs, or `--demo-synthetic`
to generate a self-contained synthetic ocean + bathymetry + crustal bundle offline.

Usage:
    tools/fetch_environment.py --demo-synthetic --out-profile profile.yaml --out-env site.yaml --out-bathy bathy.yaml
    tools/fetch_environment.py --woa woa23.nc --cast argo.nc --gebco gebco.nc --lat 36.5 --lon -122.2 --out-env site.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fetch_environment.py",
        description=(
            "Resolve clean-room ocean SSP ladder (cast -> forecast -> woa23), optional live AUV CTD "
            "dive-bin blending (cast_anchor_local), GEBCO tangent-plane bathymetry, and Hamilton + "
            "CRUST1.0 seabed/basement provenance into gpusonar YAML/JSON configs."
        ),
    )
    p.add_argument("--woa", default=None, help="WOA23 NetCDF4/HDF5, CSV, JSON, or YAML file (or URL with --live)")
    p.add_argument("--cast", default=None, help="Argo/vehicle CTD cast NetCDF4/HDF5, CSV, JSON, or YAML file")
    p.add_argument("--forecast", default=None, help="Ocean forecast profile NetCDF4/HDF5, CSV, JSON, or YAML file")
    p.add_argument("--gebco", default=None, help="GEBCO/EMODnet NetCDF4/HDF5, ESRI ASCII (.asc), JSON, or YAML grid")
    p.add_argument("--crust1", default=None, help="CRUST1.0 row name or ASCII/JSON/YAML crustal tile")
    p.add_argument("--sediment", default=None, help="Explicit sediment name from configs/sediments.yaml")
    p.add_argument(
        "--blend-cast",
        default=None,
        help="Live multi-ping vehicle CTD bins (CSV/JSON/YAML with depth_m/z_bins, speed_m_s/c_bins, counts)",
    )
    p.add_argument("--lat", type=float, default=36.6, help="Site latitude in decimal degrees north (default: 36.6)")
    p.add_argument("--lon", type=float, default=-122.1, help="Site longitude in decimal degrees east (default: -122.1)")
    p.add_argument("--lat-bounds", type=float, nargs=2, default=None, metavar=("LAT_MIN", "LAT_MAX"), help="GEBCO crop latitude bounds")
    p.add_argument("--lon-bounds", type=float, nargs=2, default=None, metavar=("LON_MIN", "LON_MAX"), help="GEBCO crop longitude bounds")
    p.add_argument("--month", type=int, default=None, help="Climatology month 1..12")
    p.add_argument("--ph", type=float, default=8.0, help="Site seawater pH for Francois-Garrison boric-acid term (default: 8.0)")
    p.add_argument("--equation", choices=("mackenzie", "teos10_poly"), default="mackenzie", help="Seawater sound-speed equation")
    p.add_argument("--ref-epoch", default=None, help="Reference UTC timestamp (epoch seconds or ISO-8601) for cast age check")
    p.add_argument("--max-days", type=float, default=7.0, help="Maximum cast/forecast age in days (default: 7.0)")
    p.add_argument("--max-distance-km", type=float, default=100.0, help="Maximum cast/forecast offset in km (default: 100.0)")
    p.add_argument("--anchor-local-c", type=float, default=None, help="Measured local sound speed [m/s] at --anchor-depth-m")
    p.add_argument("--anchor-depth-m", type=float, default=None, help="Depth [m] of --anchor-local-c sensor")
    p.add_argument("--decay-m", type=float, default=75.0, help="Vertical exponential decay scale [m] for local/live CTD anchoring")
    p.add_argument("--name", default="fetched_site", help="Environment name for --out-env (default: fetched_site)")
    p.add_argument("--water-depth-m", type=float, default=None, help="Override site water depth [m]")
    p.add_argument("--wind-speed-m-s", type=float, default=5.0, help="Site 10 m wind speed [m/s] (default: 5.0)")
    p.add_argument("--live", action="store_true", help="Allow opt-in HTTP/ERDDAP network fetches when URLs are supplied")
    p.add_argument("--demo-synthetic", action="store_true", help="Generate a self-contained offline synthetic bundle")
    p.add_argument("--out-profile", default=None, help="Output YAML path for resolved sound-speed profile")
    p.add_argument("--out-env", default=None, help="Output YAML path for gpusonar site environment config")
    p.add_argument("--out-bathy", default=None, help="Output YAML path for 2-D local tangent-plane bathymetry grid")
    p.add_argument("--json", nargs="?", const="-", default=None, help="Write JSON bundle summary to path (or '-' for stdout)")
    return p


def _load_blend_bins(path_str: str):
    from gpusonar.environment_feeds import load_yaml_mapping

    p = pathlib.Path(path_str)
    suf = p.suffix.lower()
    if suf == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
    elif suf in (".yaml", ".yml"):
        data = load_yaml_mapping(p)
    elif suf == ".csv":
        with open(p, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        return (
            [float(r.get("z_bins") or r.get("depth_m") or r["depth"]) for r in rows],
            [float(r.get("c_bins") or r.get("speed_m_s") or r["c_m_s"]) for r in rows],
            [float(r.get("counts") or r.get("count", 1.0)) for r in rows],
        )
    else:
        raise ValueError(f"{p}: unsupported --blend-cast format (use .csv, .json, or .yaml)")
    z = data.get("z_bins") if "z_bins" in data else data["depth_m"]
    c = data.get("c_bins") if "c_bins" in data else data["speed_m_s"]
    n = data.get("counts", [1.0] * len(z))
    return z, c, n


def _make_demo_inputs(lat: float, lon: float):
    import numpy as np

    depths = [0.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 4000.0]
    temps = [16.5, 16.0, 13.5, 10.2, 8.4, 5.8, 3.9, 2.4, 1.6]
    sals = [33.6, 33.65, 33.8, 34.0, 34.15, 34.35, 34.5, 34.6, 34.68]
    t_sd = [0.65, 0.60, 0.55, 0.40, 0.30, 0.18, 0.10, 0.06, 0.04]
    woa = {"depths_m": depths, "temperature_c": temps, "salinity_psu": sals, "t_sd": t_sd}

    g_lat = np.linspace(lat - 0.04, lat + 0.04, 9)
    g_lon = np.linspace(lon - 0.04, lon + 0.04, 9)
    yy, xx = np.meshgrid(g_lon - lon, g_lat - lat)
    # Gentle canyon deepening offshore from 650 m to 1150 m
    elev = -(900.0 - 4500.0 * yy + 1500.0 * xx)
    bathy_src = {"lat": g_lat.tolist(), "lon": g_lon.tolist(), "elevation": elev.tolist()}

    live_z = [10.0, 30.0, 60.0, 90.0, 120.0]
    live_c = [1509.8, 1507.4, 1500.9, 1493.8, 1490.6]
    live_n = [12.0, 18.0, 20.0, 16.0, 10.0]
    return woa, bathy_src, (live_z, live_c, live_n)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.demo_synthetic and args.woa is None and args.cast is None and args.forecast is None:
        parser.error("supply at least one of --woa, --cast, --forecast, or --demo-synthetic")

    root = pathlib.Path(__file__).resolve().parents[1]
    py_root = str(root / "python")
    if py_root not in sys.path:
        sys.path.insert(0, py_root)

    from gpusonar import environment_feeds as feeds

    if args.demo_synthetic:
        woa_src, gebco_src, demo_blend = _make_demo_inputs(args.lat, args.lon)
        cast_src, forecast_src = None, None
    else:
        woa_src, cast_src, forecast_src, gebco_src, demo_blend = args.woa, args.cast, args.forecast, args.gebco, None

    ref_ep = feeds._parse_epoch_s(args.ref_epoch)
    ladder = feeds.resolve_ssp_ladder(
        args.lat,
        args.lon,
        cast=cast_src,
        forecast=forecast_src,
        woa=woa_src,
        ref_epoch_s=ref_ep,
        month=args.month,
        pH=args.ph,
        equation=args.equation,
        max_days=args.max_days,
        max_distance_km=args.max_distance_km,
        anchor_local_c=args.anchor_local_c,
        anchor_depth_m=args.anchor_depth_m,
        anchor_decay_m=args.decay_m,
        allow_network=bool(args.live),
    )
    profile = ladder["profile"]

    if args.blend_cast is not None or demo_blend is not None:
        import numpy as np

        zb, cb, cnt = _load_blend_bins(args.blend_cast) if args.blend_cast is not None else demo_blend
        blended = feeds.blend_live_cast_into_profile(
            zb,
            cb,
            cnt,
            profile["depths_m"],
            profile["speeds_m_s"],
            profile.get("sigma_m_s"),
            decay_m=args.decay_m,
        )
        blended["pH"] = profile.get("pH", args.ph)
        if profile.get("temperature_c") is not None:
            blended["temperature_c"] = [
                float(v) for v in np.interp(blended["depths_m"], profile["depths_m"], profile["temperature_c"])
            ]
        if profile.get("salinity_psu") is not None:
            blended["salinity_psu"] = [
                float(v) for v in np.interp(blended["depths_m"], profile["depths_m"], profile["salinity_psu"])
            ]
        blended["lat"] = args.lat
        blended["lon"] = args.lon
        blended["equation"] = args.equation
        profile = blended

    bathy = None
    if gebco_src is not None:
        lat_b = args.lat_bounds if args.lat_bounds is not None else [args.lat - 0.05, args.lat + 0.05]
        lon_b = args.lon_bounds if args.lon_bounds is not None else [args.lon - 0.05, args.lon + 0.05]
        bathy = feeds.load_gebco_bathymetry(
            gebco_src,
            lat_b,
            lon_b,
            origin_lat=args.lat,
            origin_lon=args.lon,
            allow_network=bool(args.live),
        )

    w_depth = (
        float(args.water_depth_m)
        if args.water_depth_m is not None
        else (
            float(bathy["median_water_depth_m"])
            if bathy is not None and bathy["median_water_depth_m"] > 0.0
            else float(profile["depths_m"][-1])
        )
    )
    c_surf = float(profile["speeds_m_s"][0])
    seabed = feeds.lookup_seabed_and_crust(
        w_depth,
        sediment_class=args.sediment,
        crust1_tile=args.crust1,
        lat=args.lat,
        lon=args.lon,
        water_sound_speed_m_s=c_surf,
    )
    env_cfg = feeds.build_environment_config(
        args.name,
        ssp_profile=profile,
        water_depth_m=w_depth,
        seabed=seabed,
        bathymetry=bathy,
        wind_speed_m_s=args.wind_speed_m_s,
    )

    if args.out_profile:
        out_p = pathlib.Path(args.out_profile)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(feeds.dump_safe_yaml(profile), encoding="utf-8")
    if args.out_env:
        out_e = pathlib.Path(args.out_env)
        out_e.parent.mkdir(parents=True, exist_ok=True)
        out_e.write_text(feeds.dump_safe_yaml(env_cfg), encoding="utf-8")
    if args.out_bathy and bathy is not None:
        out_b = pathlib.Path(args.out_bathy)
        out_b.parent.mkdir(parents=True, exist_ok=True)
        bathy_yaml = {"x": bathy["x"], "y": bathy["y"], "depth": bathy["depth"]}
        out_b.write_text(feeds.dump_safe_yaml(bathy_yaml), encoding="utf-8")

    bundle = feeds.to_plain_python(
        {
            "selected_rung": profile["provenance"].get("rung", ladder["selected_rung"]),
            "ladder": ladder["provenance"],
            "environment": env_cfg,
            "seabed": seabed,
            "bathymetry_summary": (
                {
                    "nx": len(bathy["x"]),
                    "ny": len(bathy["y"]),
                    "median_water_depth_m": bathy["median_water_depth_m"],
                    "land_fraction": bathy["land_fraction"],
                }
                if bathy is not None
                else None
            ),
        }
    )

    if args.json is not None:
        text = json.dumps(bundle, indent=2) + "\n"
        if args.json == "-":
            sys.stdout.write(text)
        else:
            jp = pathlib.Path(args.json)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(text, encoding="utf-8")
    elif not (args.out_profile or args.out_env or args.out_bathy):
        sys.stdout.write(feeds.dump_safe_yaml(env_cfg))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
