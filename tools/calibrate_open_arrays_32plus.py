#!/usr/bin/env python3
"""End-to-end Wave 5 calibration on the real SWellEx-96 horizontal arrays: HLA North (27 channels) and HLA South (28),
and two sets made from them (a 32-element set and all 55).

Downloads (or reuses cached files in `--work-dir`) the public SWellEx-96 Event S5 archive
(`positions_hlanorth.txt`, `positions_hlasouth.txt`, `ctds.tar.gz`, `gps.tar.gz`, and the
first ~90 s streamed from `J1312340.hla.north.sio.gz` & `J1312340.hla.south.sio.gz`), runs:

1. Real CTD sound-speed profile extraction (`ctds/i9605.prn`) & R/V Sproul GPS track
   (`gps/Sproul/MicroMariner/05-10-96.txt`, +01:03 UTC offset);
2. Passive BTR (`DAS` + `MVDR`), Event S5 tonal comb tracking, rank-1 directional projection,
   ambient noise PSD, and pairwise `sinc(2fd/c)` spatial coherence across:
   - 27-ch `HLA North` (351 baselines; source ~2.9 km away, inside the near field 2L^2/lambda ~23 km at ~300 Hz),
   - 28-ch `HLA South` (378 baselines; plane-wave and a 500 m range focus; the GPS puts the source at 427 m),
   - a 32-element set: the 27 North elements plus the first 5 South elements, about 2.97 km away (496 baselines);
     NOT a contiguous array: two groups far apart, so its "bearing" is not one array's,
   - 55-ch combined `HLA North + HLA South` (1,485 baselines);
3. Matched 32-ch `gpusonar` passive simulation (`popoto_long_range` + explicit 32-el array + real CTD SSP + Wenz
   noise whose wind and shipping were CHOSEN to match the real 1 kHz level, so that agreement is set, not found; the
   real spectral slope and band-centre level are not matched) + `ship_signature` + Event S5 tonals;
4. Active 32-ch `flank_32` `calibrate_flank_beamspace` `[range, bearing]` reverberation +
   azimuthal clutter anisotropy check: SYNTHETIC (a known offset injected into a simulated scene), not real data.

Writes derived JSON, YAML-1.1 scenario overrides, and a 4-panel diagnostic figure without
ever committing raw `.sio.gz` data (`--cleanup` removes `--work-dir`).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

SWELLEX_BASE_URL = "https://swellex96.ucsd.edu/downloads"
DEFAULT_WORK_DIR = Path("/tmp/open_data_cal/w5_arr")
DEFAULT_OUT_JSON = ROOT / "docs" / "calibration" / "open_array_32plus_swellex96.json"
DEFAULT_OUT_YAML = ROOT / "docs" / "calibration" / "open_array_32plus_swellex96.yaml"
DEFAULT_OUT_FIG = ROOT / "docs" / "figures" / "calibration" / "open_array_32plus_swellex96.png"

# Published SWellEx-96 Event S5 element #1 anchor coordinates and hydrophone calibration
# (`https://swellex96.ucsd.edu/hla_north.htm`, `hla_south.htm`, `s5.htm`).
HLA_NORTH_ANCHOR = {"lat_deg": 32.0 + 39.24 / 60.0, "lon_deg": -(117.0 + 21.72 / 60.0), "depth_m": 213.0}
HLA_SOUTH_ANCHOR = {"lat_deg": 32.0 + 37.66 / 60.0, "lon_deg": -(117.0 + 21.41 / 60.0), "depth_m": 198.0}
SWELLEX_SENSOR_CAL_DB = 78.67  # dB re 1 uPa per count -> sensitivity_db = -78.67
SWELLEX_S5_HIGH_TONES_HZ = [49.0, 64.0, 79.0, 94.0, 112.0, 130.0, 148.0, 166.0, 201.0, 235.0, 283.0, 338.0, 388.0]
SWELLEX_S5_SHALLOW_TONES_HZ = [109.0, 127.0, 145.0, 163.0, 198.0, 232.0, 280.0, 335.0, 385.0]


def _download_file(url: str, dst: Path, *, max_bytes: int | None = None) -> Path:
    """Download `url` to `dst` (streaming up to `max_bytes` if set)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "gpusonar-open-cal/1.0"})
    tmp = dst.with_suffix(dst.suffix + ".part")
    written = 0
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        while True:
            chunk_sz = 65536
            if max_bytes is not None:
                rem = max_bytes - written
                if rem <= 0:
                    break
                chunk_sz = min(chunk_sz, rem)
            blk = resp.read(chunk_sz)
            if not blk:
                break
            out.write(blk)
            written += len(blk)
    tmp.replace(dst)
    return dst


def ensure_swellex96_files(work_dir: Path, *, fetch: bool = True) -> dict[str, Path]:
    """Ensure required SWellEx-96 files exist in `work_dir`, reusing cached files first."""
    work_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("pos_north", "positions_hlanorth.txt", f"{SWELLEX_BASE_URL}/positions_hlanorth.txt", 100, None),
        ("pos_south", "positions_hlasouth.txt", f"{SWELLEX_BASE_URL}/positions_hlasouth.txt", 100, None),
        ("ctds", "ctds.tar.gz", f"{SWELLEX_BASE_URL}/ctds.tar.gz", 10000, None),
        ("gps", "gps.tar.gz", f"{SWELLEX_BASE_URL}/gps.tar.gz", 10000, None),
        ("sio_north", "north_20mb.sio.gz", f"{SWELLEX_BASE_URL}/J1312340.hla.north.sio.gz", 1_000_000, 20 * 1024 * 1024),
        ("sio_south", "south_20mb.sio.gz", f"{SWELLEX_BASE_URL}/J1312340.hla.south.sio.gz", 1_000_000, 20 * 1024 * 1024),
    ]
    alt_names = {
        "sio_north": ["north_20mb.sio.gz", "J1312340.hla.north.sio.gz"],
        "sio_south": ["south_20mb.sio.gz", "J1312340.hla.south.sio.gz"],
    }

    paths: dict[str, Path] = {}
    for key, fname, url, min_sz, max_bytes in specs:
        found = None
        for cand in alt_names.get(key, [fname]):
            p = work_dir / cand
            if p.is_file() and p.stat().st_size >= min_sz:
                found = p
                break
        if found is None:
            if not fetch:
                raise FileNotFoundError(f"missing {fname} in {work_dir} (pass --fetch-and-run to download)")
            found = _download_file(url, work_dir / fname, max_bytes=max_bytes)
        paths[key] = found
    return paths


def load_hla_positions(path: Path) -> np.ndarray:
    """Load `(North, East, Down)` coordinates from SWellEx-96 `positions_hla*.txt`."""
    rows: list[list[float]] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.strip().split()
            if not parts or parts[0].lower().startswith("element"):
                continue
            rows.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not rows:
        raise ValueError(f"no element rows found in {path}")
    return np.asarray(rows, dtype=np.float64)


def latlon_to_local_ne(lat_deg: float, lon_deg: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
    """Convert WGS84 `(lat, lon)` degrees to local `(North, East)` metres relative to `(ref_lat, ref_lon)`."""
    m_per_deg_lat = 110899.0
    m_per_deg_lon = 111319.5 * math.cos(math.radians(ref_lat))
    return (lat_deg - ref_lat) * m_per_deg_lat, (lon_deg - ref_lon) * m_per_deg_lon


def extract_ctd_profile(ctds_tar: Path, cast_name: str = "ctds/i9605.prn", max_depth_m: float = 213.0) -> dict:
    """Extract decimated real SWellEx-96 CTD sound-speed profile from `ctds.tar.gz`."""
    with tarfile.open(ctds_tar, "r:gz") as tf:
        data = np.loadtxt(tf.extractfile(cast_name))
    z_raw = data[:, 0]
    t_raw = data[:, 1]
    s_raw = data[:, 2]
    c_raw = data[:, 3]

    # Sample key inflection depths + extend smoothly to 213 m bottom using bottom value.
    z_grid = [0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 80.0, 100.0, 130.0, float(z_raw[-1])]
    c_grid = [float(np.interp(zg, z_raw, c_raw)) for zg in z_grid]
    if max_depth_m > z_raw[-1]:
        z_grid.append(float(max_depth_m))
        c_grid.append(float(c_raw[-1]))

    return {
        "cast": cast_name,
        "z_max_measured_m": float(z_raw[-1]),
        "surface_temp_c": float(t_raw[0]),
        "surface_salinity_psu": float(s_raw[0]),
        "bottom_sound_speed_m_s": float(c_raw[-1]),
        "mean_sound_speed_m_s": float(np.mean(c_raw)),
        "depth_m": [round(float(z), 2) for z in z_grid],
        "speed_m_s": [round(float(c), 3) for c in c_grid],
    }


def extract_sproul_gps_track(
    gps_tar: Path,
    *,
    start_utc: datetime.datetime,
    duration_s: float,
    pos_north_anchor: dict,
    pos_south_anchor: dict,
    centroid_55_rel_n: np.ndarray,
) -> dict:
    """Parse R/V Sproul MicroMariner GPS track (`05-10-96.txt`, +01:03 UTC correction)."""
    with tarfile.open(gps_tar, "r:gz") as tf:
        txt = tf.extractfile("gps/Sproul/MicroMariner/05-10-96.txt").read().decode("latin1", errors="replace")

    samples: list[dict] = []
    for line in txt.splitlines():
        m = re.match(r"(\d{2}):(\d{2})\s+(\d+)\s+([\d.]+)\s+N\s+(\d+)\s+([\d.]+)\s+W", line.strip())
        if not m:
            continue
        hh, mm = int(m.group(1)), int(m.group(2))
        lat = int(m.group(3)) + float(m.group(4)) / 60.0
        lon = -(int(m.group(5)) + float(m.group(6)) / 60.0)
        # MicroMariner lags UTC by 01:03 (`gps/Sproul/MicroMariner/README`).
        t_utc = datetime.datetime(1996, 5, 10, hh, mm, 0) + datetime.timedelta(minutes=1, seconds=3)
        dt = (t_utc - start_utc).total_seconds()
        if -90.0 <= dt <= duration_s + 120.0:
            dn_n, de_n = latlon_to_local_ne(lat, lon, pos_north_anchor["lat_deg"], pos_north_anchor["lon_deg"])
            dn_s, de_s = latlon_to_local_ne(lat, lon, pos_south_anchor["lat_deg"], pos_south_anchor["lon_deg"])
            dn_55 = dn_n - float(centroid_55_rel_n[0])
            de_55 = de_n - float(centroid_55_rel_n[1])
            samples.append({
                "t_rel_s": float(dt),
                "utc": t_utc.strftime("%H:%M:%S"),
                "lat_deg": float(lat),
                "lon_deg": float(lon),
                "north_m_from_hla_n": float(dn_n),
                "east_m_from_hla_n": float(de_n),
                "range_m_from_hla_n": float(math.hypot(dn_n, de_n)),
                "bearing_deg_from_hla_n": float((math.degrees(math.atan2(de_n, dn_n)) + 180.0) % 360.0 - 180.0),
                "range_m_from_hla_s": float(math.hypot(dn_s, de_s)),
                "bearing_deg_from_hla_s": float((math.degrees(math.atan2(de_s, dn_s)) + 180.0) % 360.0 - 180.0),
                "range_m_from_55_ctr": float(math.hypot(dn_55, de_55)),
                "bearing_deg_from_55_ctr": float((math.degrees(math.atan2(de_55, dn_55)) + 180.0) % 360.0 - 180.0),
            })

    mid_t = 0.5 * duration_s
    t_arr = np.array([s["t_rel_s"] for s in samples], dtype=np.float64)
    dn_mid = float(np.interp(mid_t, t_arr, [s["north_m_from_hla_n"] for s in samples]))
    de_mid = float(np.interp(mid_t, t_arr, [s["east_m_from_hla_n"] for s in samples]))
    brg_n_mid = float((math.degrees(math.atan2(de_mid, dn_mid)) + 180.0) % 360.0 - 180.0)

    dn_s_mid = float(np.interp(mid_t, t_arr, [s["range_m_from_hla_s"] * math.cos(math.radians(s["bearing_deg_from_hla_s"])) for s in samples]))
    de_s_mid = float(np.interp(mid_t, t_arr, [s["range_m_from_hla_s"] * math.sin(math.radians(s["bearing_deg_from_hla_s"])) for s in samples]))
    brg_s_mid = float((math.degrees(math.atan2(de_s_mid, dn_s_mid)) + 180.0) % 360.0 - 180.0)

    dn_55_mid = dn_mid - float(centroid_55_rel_n[0])
    de_55_mid = de_mid - float(centroid_55_rel_n[1])
    brg_55_mid = float((math.degrees(math.atan2(de_55_mid, dn_55_mid)) + 180.0) % 360.0 - 180.0)

    return {
        "midpoint_t_s": float(mid_t),
        "midpoint_from_hla_north": {
            "north_m": round(dn_mid, 1),
            "east_m": round(de_mid, 1),
            "range_m": round(math.hypot(dn_mid, de_mid), 1),
            "bearing_deg": round(brg_n_mid, 2),
        },
        "midpoint_from_hla_south": {
            "range_m": round(math.hypot(dn_s_mid, de_s_mid), 1),
            "bearing_deg": round(brg_s_mid, 2),
        },
        "midpoint_from_55_centroid": {
            "range_m": round(math.hypot(dn_55_mid, de_55_mid), 1),
            "bearing_deg": round(brg_55_mid, 2),
        },
        "samples": samples,
    }


def _make_curved_32ch_positions() -> list[list[float]]:
    """Build a 32-element 240 m curved horizontal flank array matching HLA North orientation + bow."""
    n_el = 32
    s_idx = np.linspace(0.0, 1.0, n_el)
    th = np.radians(34.5)
    bow = 13.0 * np.sin(np.pi * s_idx)
    el_n = 240.0 * s_idx * np.cos(th) - bow * np.sin(th)
    el_e = 240.0 * s_idx * np.sin(th) + bow * np.cos(th)
    el_n -= float(np.mean(el_n))
    el_e -= float(np.mean(el_e))
    return [[round(float(el_n[i]), 4), round(float(el_e[i]), 4), 0.0] for i in range(n_el)]


def _run_matched_32ch_passive_sim(ctd: dict, cal_n, gps_mid_n: dict) -> tuple[dict, object]:
    """Run a calibrated 32-ch `gpusonar` passive simulation matching SWellEx-96 Event S5."""
    from gpusonar import core
    from gpusonar.sim import run_scenario
    from gpusonar.simcal_array import calibrate_passive_array_btr

    el_pos = _make_curved_32ch_positions()
    # Wenz wind 12 m/s and shipping 0.9 are CHOSEN so the simulated 1 kHz level lands on the real one (~70.9 dB): the
    # 70.90 vs 69.88 dB agreement is tuned in here, not a prediction. The real slope (-19.52 dB/decade) and band-centre
    # level (87.43 dB) are not matched by this noise (-6.28 dB/decade, 75.19 dB; docs/calibration/open_array_32plus_swellex96.json).
    tones = [
        {"frequency": round(float(t["frequency_hz"]), 2), "level_db": 158.0}
        for t in (cal_n.detected_tones or [])[:8]
    ]
    if not tones:
        tones = [{"frequency": f, "level_db": 158.0} for f in (112.0, 145.0, 163.0, 198.0, 235.0, 280.0, 335.0)]

    sim_cfg = {
        "name": "open_array_32plus_swellex96_calibrated",
        "sonar": "popoto_long_range",
        "fidelity": "image_source",
        "sonar_overrides": {
            "array": {"layout": "explicit", "positions": el_pos},
            "receive": {
                "kind": "real",
                "sample_rate": 3276.8,
                "sensitivity_db": -SWELLEX_SENSOR_CAL_DB,
                "gain_db": 0.0,
                "adc": False,
                "window": {"range": [0.0, 15.0e+3]},
            },
        },
        "environment": {
            "water_depth_m": 213.0,
            "reference_depth_m": 213.0,
            "bottom": "fine_sand",
            "absorption": "none",
            "profile": {
                "depth_m": ctd["depth_m"],
                "speed_m_s": ctd["speed_m_s"],
            },
        },
        "propagation": {"surface_z": 0.0, "max_order": 1},
        "platform": {"position": [0.0, 0.0, 213.0], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
        "pings": {"count": 2, "interval": 20.0, "transmit": False},
        "scene": [],
        "sources": [
            {
                "label": "rv_sproul_towed_j15_j13",
                "origin": [float(gps_mid_n["north_m"]), float(gps_mid_n["east_m"]), 54.0],
                "velocity": [2.5, 0.0, 0.0],
                "signal": [
                    {
                        "type": "ship_signature",
                        "speed_kts": 5.0,
                        "length_m": 55.0,
                        "level_offset_db": 0.0,
                        "cavitation_band": [40.0, 1200.0],
                    },
                    {"type": "tonals", "lines": tones},
                ],
            }
        ],
        "receiver": {
            "adc": False,
            "ambient_noise": {
                "model": "wenz",
                "wind_speed": 12.0,
                "shipping": 0.9,
                "coherence": "isotropic",
            },
        },
        "seed": 42,
    }

    res = run_scenario(sim_cfg, backend=core.Backend.Host)
    x_sim = np.concatenate([r.samples.array for r in res.records], axis=1)
    rx_sim = res.records[0].rx_positions()
    cal_sim = calibrate_passive_array_btr(
        x_sim,
        res.records[0].samples.sample_rate,
        rx_sim,
        float(ctd["bottom_sound_speed_m_s"]),
        f_band=(45.0, 450.0),
        nfft=4096,
        sensitivity_db=-SWELLEX_SENSOR_CAL_DB,
        levels="absolute",
    )
    return sim_cfg, cal_sim


def _run_active_32ch_beamspace_check():
    """Verify `calibrate_flank_beamspace` on a 32-ch `flank_32` active scenario with +4 dB bottom & +6 dB noise."""
    from gpusonar import core
    from gpusonar.sim import run_scenario
    from gpusonar.simcal_array import calibrate_flank_beamspace

    base_cfg = {
        "name": "flank_32_beamspace_check",
        "sonar": "flank_32",
        "fidelity": "image_source",
        "sonar_overrides": {
            "transmit": {"waveform": {"duration": 0.2}},
            "receive": {"sample_rate": 32.0e+3, "window": {"range": [250.0, 1200.0]}},
        },
        "environment": {
            "base": "coastal_12c_sand",
            "water_depth_m": 100.0,
            "wind_speed_m_s": 5.0,
            "absorption": "ainslie_mccolm",
        },
        "propagation": {"surface_z": 0.0, "max_order": 1},
        "platform": {"position": [0.0, 0.0, 30.0], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
        "pings": {"count": 2, "interval": 4.0},
        "scene": [{"type": "points", "label": "target", "positions": [[150.0, 750.0, 50.0]], "target_strength_db": 8.0}],
        "reverberation": [
            {"model": "lambert", "boundary_z": 100.0, "mu_db": -27.0},
            {"model": "chapman_harris", "boundary_z": 0.0},
        ],
        "receiver": {"adc": False, "ambient_noise": {"level_db": 55.0}},
        "seed": 11,
    }
    obs_cfg = json.loads(json.dumps(base_cfg))
    obs_cfg["reverberation"][0]["mu_db"] = -23.0  # +4.0 dB bottom reverberation
    obs_cfg["receiver"]["ambient_noise"]["level_db"] = 61.0  # +6.0 dB ambient noise
    obs_cfg["seed"] = 99
    obs_res = run_scenario(obs_cfg, backend=core.Backend.Host)

    cal_bs = calibrate_flank_beamspace(
        obs_res.records,
        base_cfg,
        n_beams=31,
        fov_deg=120.0,
        bins=28,
        oversample=2,
        pings=2,
        beamformer="farfield",
        levels="absolute",
        backend=core.Backend.Host,
    )
    return cal_bs


def _save_4panel_figure(
    out_fig: Path,
    pos_n: np.ndarray,
    pos_s_rel: np.ndarray,
    ctd: dict,
    gps: dict,
    cal_n,
    cal_s_foc,
    cal_32,
    cal_55,
    cal_sim,
    cal_bs,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), constrained_layout=True)

    # Panel 1: 55-ch 2-D array layout + R/V Sproul GPS track + real CTD SSP inset.
    ax = axes[0, 0]
    ax.scatter(pos_n[:, 1], pos_n[:, 0], s=22, c="#1f77b4", label=f"HLA North ({len(pos_n)} ch, z=213 m)")
    ax.scatter(pos_s_rel[:, 1], pos_s_rel[:, 0], s=22, c="#ff7f0e", zorder=4, label=f"HLA South ({len(pos_s_rel)} ch, z=198 m)")
    sp_e = [s["east_m_from_hla_n"] for s in gps["samples"]]
    sp_n = [s["north_m_from_hla_n"] for s in gps["samples"]]
    ax.plot(sp_e, sp_n, "-", color="#2ca02c", lw=1.8, zorder=3, label="R/V Sproul GPS track")
    ax.scatter(
        [gps["midpoint_from_hla_north"]["east_m"]],
        [gps["midpoint_from_hla_north"]["north_m"]],
        s=85, marker="*", color="#d62728", zorder=5, label="Sproul @ 23:40:45 UTC",
    )
    ax.set_xlabel("East relative to HLA North #1 (m)")
    ax.set_ylabel("North relative to HLA North #1 (m)")
    ax.set_title("1. SWellEx-96 55-ch Dual-HLA Geometry & Real CTD SSP", loc="left", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper left", fontsize=8, frameon=True, framealpha=0.92)
    ax.set_xlim(-900, 900)
    ax.set_ylim(-3600, 500)

    # CTD inset placed in open SW quadrant so HLA South (SE) & Sproul track remain unobstructed.
    ax_ssp = ax.inset_axes([0.13, 0.14, 0.34, 0.36])
    ax_ssp.patch.set_alpha(0.94)
    ax_ssp.plot(ctd["speed_m_s"], ctd["depth_m"], color="#0b4f6c", lw=1.6)
    ax_ssp.invert_yaxis()
    ax_ssp.set_title(ctd["cast"], fontsize=7.5)
    ax_ssp.set_xlabel("c (m/s)", fontsize=7)
    ax_ssp.set_ylabel("z (m)", fontsize=7)
    ax_ssp.tick_params(labelsize=6.5)
    ax_ssp.grid(True, alpha=0.25)

    # Panel 2: Real 27/55-ch MVDR BTR vs R/V Sproul GPS bearing + 28-ch near-field focused peak.
    ax = axes[0, 1]
    btr_n = cal_n.btr_mvdr_tone_db if cal_n.btr_mvdr_tone_db is not None else cal_n.btr_mvdr_bb_db
    im = ax.pcolormesh(
        cal_n.bearings_deg,
        cal_n.times_s,
        btr_n,
        shading="auto",
        cmap="viridis",
        vmin=-6.0,
        vmax=float(np.percentile(btr_n, 99.5)),
    )
    fig.colorbar(im, ax=ax, pad=0.02, label="MVDR power rel. median (dB)")
    ax.plot(cal_n.bearing_track_mvdr_deg, cal_n.times_s, "w.-", lw=1.1, ms=3.5, label=f"27-ch MVDR ({cal_n.mvdr_bearing_deg:+.1f}°)")
    gps_brg_n = gps["midpoint_from_hla_north"]["bearing_deg"]
    ax.axvline(gps_brg_n, color="#ff4d4d", ls="--", lw=1.8, label=f"Sproul GPS ({gps_brg_n:+.1f}°)")
    ax.axvline(cal_55.mvdr_bearing_deg, color="#00e5ff", ls=":", lw=1.6, label=f"55-ch MVDR ({cal_55.mvdr_bearing_deg:+.1f}°)")
    ax.set_xlabel("Compass bearing clockwise from North (deg)")
    ax.set_ylabel("Time from 23:40:00 UTC (s)")
    ax.set_title(
        f"2. Real SWellEx-96 MVDR BTR (P/S margin {cal_n.port_starboard_margin_db:+.2f} dB; "
        f"HLA-S near-field focus peak {cal_s_foc.mvdr_bearing_deg:+.0f}°: a focused-scan peak, not a resolved bearing)",
        loc="left", fontsize=10.5, fontweight="bold",
    )
    ax.legend(loc="upper left", fontsize=8, frameon=True, framealpha=0.92)

    # Panel 3: Real vs Calibrated 32-ch gpusonar Noise PSD & Pairwise sinc(2fd/c) Coherence.
    ax = axes[1, 0]
    ax.semilogx(cal_n.frequencies_hz, cal_n.ambient_psd_db, color="#1f77b4", lw=1.3, alpha=0.85,
                label=f"Real 27-ch ambient ({cal_n.spectral_level_db_1khz:.1f} dB@1k, {cal_n.spectral_slope_db_per_decade:+.1f} dB/dec)")
    ax.semilogx(cal_32.frequencies_hz, cal_32.ambient_psd_db, color="#ff7f0e", lw=1.1, alpha=0.75,
                label=f"Real 32-ch (27 N + 5 S, not contiguous; {cal_32.spectral_level_db_1khz:.1f} dB@1k)")
    ax.semilogx(cal_sim.frequencies_hz, cal_sim.ambient_psd_db, color="#2ca02c", lw=1.5, ls="--",
                label=f"Calibrated 32-ch gpusonar ({cal_sim.spectral_level_db_1khz:.1f} dB@1k)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Ambient PSD (dB re 1 uPa^2/Hz)")
    ax.set_title("3. Real vs Calibrated 32-ch Noise PSD & Pairwise sinc(2fd/c) Coherence", loc="left", fontsize=10.5, fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92)

    # Coherence scatter inset inside Panel 3
    ax_coh = ax.inset_axes([0.14, 0.14, 0.41, 0.34])
    ax_coh.patch.set_alpha(0.94)
    d_n = cal_n.pair_spacings_m
    order_n = np.argsort(d_n)
    ax_coh.scatter(d_n[order_n], cal_n.pair_coherence_emp[order_n], s=5, alpha=0.45, color="#1f77b4", label="Real 27-ch")
    ax_coh.plot(d_n[order_n], cal_n.pair_coherence_iso[order_n], "-", color="#0b0b0b", lw=1.2, label="sinc(2fd/c)")
    d_sim = cal_sim.pair_spacings_m
    order_s = np.argsort(d_sim)
    ax_coh.plot(d_sim[order_s], cal_sim.pair_coherence_emp[order_s], "--", color="#2ca02c", lw=1.1, label="Sim 32-ch")
    ax_coh.set_xlim(0.0, 120.0)
    ax_coh.set_xlabel("Pair spacing d (m)", fontsize=7)
    ax_coh.set_ylabel("Coherence", fontsize=7)
    ax_coh.set_title(f"RMS: real {cal_n.pairwise_coherence_rms_projected:.3f}, sim {cal_sim.pairwise_coherence_rms_projected:.3f}", fontsize=7)
    ax_coh.tick_params(labelsize=6.5)
    ax_coh.grid(True, alpha=0.25)

    # Panel 4: Active 32-ch `calibrate_flank_beamspace` check.
    ax = axes[1, 1]
    ax.plot(cal_bs.ranges, cal_bs.observed_db, "k-", lw=2.0, label="Observed 32-ch beam-space")
    ax.plot(cal_bs.ranges, cal_bs.fitted_db, "--", color="#eb6834", lw=1.6,
            label=f"NNLS fit ({cal_bs.rms_residual_db:.2f} dB RMS, 2D {cal_bs.beamspace_rms_residual_db:.2f} dB)")
    for nm, col in (("boundary:0", "#1f77b4"), ("boundary:1", "#1baf7a"), ("noise", "#8b5fd6")):
        if nm in cal_bs.parts_db:
            ax.plot(cal_bs.ranges, cal_bs.parts_db[nm], lw=1.1, alpha=0.85, color=col, label=nm)
    ax.set_xlabel("Slant range (m)")
    ax.set_ylabel("Beam-space power (dB)")
    ax.set_title(
        f"4. Active 32-ch Flank Beam-Space Check (bottom {cal_bs.boundaries[0]['offset_db']:+.2f} dB vs +4.00 dB truth)",
        loc="left", fontsize=10.5, fontweight="bold",
    )
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92)

    # Azimuthal anisotropy inset inside Panel 4
    ax_az = ax.inset_axes([0.14, 0.14, 0.39, 0.32])
    ax_az.patch.set_alpha(0.94)
    ax_az.plot(cal_bs.bearings_deg, cal_bs.observed_beam_db, "k-", lw=1.2, label="Obs")
    ax_az.plot(cal_bs.bearings_deg, cal_bs.fitted_beam_db, "--", color="#eb6834", lw=1.2, label="Fit")
    ax_az.set_xlabel("Bearing (deg)", fontsize=7)
    ax_az.set_ylabel("Rel. (dB)", fontsize=7)
    ax_az.set_title(f"Anisotropy std {cal_bs.beam_spread_db:.2f} vs {cal_bs.sim_beam_spread_db:.2f} dB", fontsize=7)
    ax_az.tick_params(labelsize=6.5)
    ax_az.grid(True, alpha=0.25)

    fig.savefig(out_fig, dpi=140)
    plt.close(fig)


def run_calibration(args: argparse.Namespace) -> dict:
    import gc
    from gpusonar.simcal import format_overrides_yaml
    from gpusonar.simcal_array import calibrate_passive_array_btr, read_sio_array

    paths = ensure_swellex96_files(Path(args.work_dir), fetch=bool(args.fetch_and_run))
    pos_n = load_hla_positions(paths["pos_north"])
    pos_s = load_hla_positions(paths["pos_south"])

    dn_sn, de_sn = latlon_to_local_ne(
        HLA_SOUTH_ANCHOR["lat_deg"], HLA_SOUTH_ANCHOR["lon_deg"],
        HLA_NORTH_ANCHOR["lat_deg"], HLA_NORTH_ANCHOR["lon_deg"],
    )
    pos_s_rel = pos_s + np.array([dn_sn, de_sn, 0.0], dtype=np.float64)
    pos_55 = np.vstack([pos_n, pos_s_rel])
    ctr_55 = pos_55.mean(axis=0)

    ctd = extract_ctd_profile(paths["ctds"], cast_name="ctds/i9605.prn", max_depth_m=213.0)
    c_array = float(ctd["bottom_sound_speed_m_s"])

    x_n, fs_n, meta_n = read_sio_array(paths["sio_north"], max_seconds=float(args.max_seconds))
    x_s, fs_s, meta_s = read_sio_array(paths["sio_south"], max_seconds=float(args.max_seconds))
    n_min = min(x_n.shape[1], x_s.shape[1])
    dur_s = float(n_min / fs_n)

    start_utc = datetime.datetime(1996, 5, 10, 23, 40, 0)
    gps = extract_sproul_gps_track(
        paths["gps"],
        start_utc=start_utc,
        duration_s=dur_s,
        pos_north_anchor=HLA_NORTH_ANCHOR,
        pos_south_anchor=HLA_SOUTH_ANCHOR,
        centroid_55_rel_n=ctr_55,
    )

    # 1) 27-ch HLA North (far-field ~2.9 km)
    cal_n = calibrate_passive_array_btr(
        x_n, fs_n, pos_n, c_array,
        f_band=(45.0, 450.0), nfft=4096,
        sensitivity_db=-SWELLEX_SENSOR_CAL_DB, levels="absolute",
        assumed_source_range_m=gps["midpoint_from_hla_north"]["range_m"],
        sound_speed_profile={"depth_m": ctd["depth_m"], "speed_m_s": ctd["speed_m_s"]},
        water_depth_m=213.0, sonar_depth_m=213.0,
    )

    # 2) 28-ch HLA South (plane-wave vs near-field 500 m spherical wavefront focus)
    cal_s_pw = calibrate_passive_array_btr(
        x_s, fs_s, pos_s, c_array,
        f_band=(45.0, 450.0), nfft=4096,
        sensitivity_db=-SWELLEX_SENSOR_CAL_DB, levels="absolute",
    )
    cal_s_foc = calibrate_passive_array_btr(
        x_s, fs_s, pos_s, c_array,
        f_band=(45.0, 450.0), nfft=4096,
        sensitivity_db=-SWELLEX_SENSOR_CAL_DB, levels="absolute",
        range_focus_m=500.0,
    )

    # 3) 32-ch horizontal slice (27 North + 5 South)
    x_32 = np.vstack([x_n[:, :n_min], x_s[:5, :n_min]])
    pos_32 = np.vstack([pos_n, pos_s_rel[:5]])
    cal_32 = calibrate_passive_array_btr(
        x_32, fs_n, pos_32, c_array,
        f_band=(45.0, 450.0), nfft=4096,
        sensitivity_db=-SWELLEX_SENSOR_CAL_DB, levels="absolute",
        range_focus_m=gps["midpoint_from_hla_north"]["range_m"],
    )
    del x_32
    gc.collect()

    # 4) 55-ch combined HLA North + HLA South (1,485 baselines)
    x_55 = np.vstack([x_n[:, :n_min], x_s[:, :n_min]])
    del x_n, x_s
    gc.collect()
    cal_55 = calibrate_passive_array_btr(
        x_55, fs_n, pos_55, c_array,
        f_band=(45.0, 450.0), nfft=4096,
        sensitivity_db=-SWELLEX_SENSOR_CAL_DB, levels="absolute",
        assumed_source_range_m=gps["midpoint_from_55_centroid"]["range_m"],
        sound_speed_profile={"depth_m": ctd["depth_m"], "speed_m_s": ctd["speed_m_s"]},
        water_depth_m=213.0, sonar_depth_m=205.5,
        range_focus_m=gps["midpoint_from_55_centroid"]["range_m"],
    )
    del x_55
    gc.collect()

    # 5) Matched 32-ch gpusonar passive simulation
    sim_cfg, cal_sim = _run_matched_32ch_passive_sim(ctd, cal_n, gps["midpoint_from_hla_north"])

    # 6) Active 32-ch flank_32 calibrate_flank_beamspace check
    cal_bs = _run_active_32ch_beamspace_check()

    def _summarize_passive(res) -> dict:
        return {
            "n_channels": int(res.n_channels),
            "n_pairs": int(res.n_pairs),
            "fs_hz": round(float(res.fs_hz), 4),
            "duration_s": round(float(res.duration_s), 2),
            "das_bearing_deg": round(float(res.das_bearing_deg), 2),
            "mvdr_bearing_deg": round(float(res.mvdr_bearing_deg), 2),
            "dominant_broadband_bearing_deg": round(float(res.dominant_broadband_bearing_deg), 2),
            "dominant_tonal_bearing_deg": round(float(res.dominant_tonal_bearing_deg), 2) if res.dominant_tonal_bearing_deg is not None else None,
            "port_starboard_margin_db": round(float(res.port_starboard_margin_db), 2),
            "spectral_level_db_1khz": round(float(res.spectral_level_db_1khz), 2),
            "spectral_slope_db_per_decade": round(float(res.spectral_slope_db_per_decade), 2),
            "level_at_center_freq_db": round(float(res.level_at_center_freq_db), 2),
            "rms_residual_db": round(float(res.rms_residual_db), 2),
            "coherence_model": res.coherence_model,
            "pairwise_coherence_rms_raw": round(float(res.pairwise_coherence_rms_raw), 4),
            "pairwise_coherence_rms_projected": round(float(res.pairwise_coherence_rms_projected), 4),
            "detected_tones": [
                {
                    "frequency_hz": round(float(t["frequency_hz"]), 2),
                    "snr_db": round(float(t["snr_db"]), 2),
                    "bearing_deg": round(float(t["bearing_deg"]), 2),
                }
                for t in res.detected_tones[:10]
            ],
        }

    summary = {
        "dataset": "SWellEx-96 Event S5 (MPL / Scripps, public academic release)",
        "recording_utc": meta_n.get("timestamp_utc"),
        "sensor_calibration_db": SWELLEX_SENSOR_CAL_DB,
        "ctd_profile": ctd,
        "gps_sproul": {
            "midpoint_t_s": gps["midpoint_t_s"],
            "midpoint_from_hla_north": gps["midpoint_from_hla_north"],
            "midpoint_from_hla_south": gps["midpoint_from_hla_south"],
            "midpoint_from_55_centroid": gps["midpoint_from_55_centroid"],
        },
        "arrays": {
            "hla_north_27ch": _summarize_passive(cal_n),
            "hla_south_28ch_planewave": _summarize_passive(cal_s_pw),
            "hla_south_28ch_focused_500m": _summarize_passive(cal_s_foc),
            "slice_32ch": _summarize_passive(cal_32),
            "combined_55ch": _summarize_passive(cal_55),
        },
        "gpusonar_32ch_calibrated_sim": _summarize_passive(cal_sim),
        "active_32ch_flank_beamspace_check": {
            "n_channels": int(cal_bs.n_channels),
            "n_beams": int(cal_bs.n_beams),
            "fov_deg": float(cal_bs.fov_deg),
            "injected_bottom_offset_db": 4.0,
            "fitted_bottom_offset_db": round(float(cal_bs.boundaries[0]["offset_db"]), 3),
            "injected_noise_level_db": 61.0,
            "fitted_noise_level_db": round(float(cal_bs.fitted_noise_level_db), 3) if cal_bs.fitted_noise_level_db is not None else None,
            "rms_residual_db": round(float(cal_bs.rms_residual_db), 3),
            "beamspace_rms_residual_db": round(float(cal_bs.beamspace_rms_residual_db), 3),
            "beam_spread_db": round(float(cal_bs.beam_spread_db), 3),
            "sim_beam_spread_db": round(float(cal_bs.sim_beam_spread_db), 3),
            "bearing_rms_residual_db": round(float(cal_bs.bearing_rms_residual_db), 3),
        },
    }

    out_json = Path(args.out_json)
    out_yaml = Path(args.out_yaml)
    out_fig = Path(args.out_fig)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.parent.mkdir(parents=True, exist_ok=True)

    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    yaml_doc = {
        "name": sim_cfg["name"],
        "sonar": sim_cfg["sonar"],
        "fidelity": sim_cfg["fidelity"],
        "sonar_overrides": sim_cfg["sonar_overrides"],
        "environment": sim_cfg["environment"],
        "propagation": sim_cfg["propagation"],
        "platform": sim_cfg["platform"],
        "pings": sim_cfg["pings"],
        "scene": sim_cfg["scene"],
        "sources": sim_cfg["sources"],
        "receiver": sim_cfg["receiver"],
        "seed": sim_cfg["seed"],
        "calibration_metrics": {
            "hla_north_27ch_mvdr_bearing_deg": float(round(cal_n.mvdr_bearing_deg, 2)),
            "gps_sproul_bearing_deg": float(gps["midpoint_from_hla_north"]["bearing_deg"]),
            "hla_north_port_starboard_margin_db": float(round(cal_n.port_starboard_margin_db, 2)),
            "real_27ch_noise_1khz_db": float(round(cal_n.spectral_level_db_1khz, 2)),
            "real_27ch_noise_slope_db_per_dec": float(round(cal_n.spectral_slope_db_per_decade, 2)),
            "real_55ch_coherence_rms": float(round(cal_55.pairwise_coherence_rms_projected, 4)),
            "sim_32ch_noise_1khz_db": float(round(cal_sim.spectral_level_db_1khz, 2)),
            "sim_32ch_coherence_rms": float(round(cal_sim.pairwise_coherence_rms_projected, 4)),
        },
    }
    out_yaml.write_text(format_overrides_yaml(yaml_doc), encoding="utf-8")

    _save_4panel_figure(out_fig, pos_n, pos_s_rel, ctd, gps, cal_n, cal_s_foc, cal_32, cal_55, cal_sim, cal_bs)

    if args.cleanup and Path(args.work_dir).exists():
        shutil.rmtree(args.work_dir)
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch-and-run", action="store_true", help="download missing SWellEx-96 files and run full calibration")
    ap.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR), help="temporary scratch directory for downloaded files")
    ap.add_argument("--max-seconds", type=float, default=90.0, help="seconds to stream from each .sio.gz archive")
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON), help="output calibration JSON path")
    ap.add_argument("--out-yaml", default=str(DEFAULT_OUT_YAML), help="output YAML-1.1 scenario overrides path")
    ap.add_argument("--out-fig", default=str(DEFAULT_OUT_FIG), help="output 4-panel diagnostic PNG path")
    ap.add_argument("--cleanup", action="store_true", help="delete --work-dir after saving outputs")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if not args.fetch_and_run and not (Path(args.work_dir) / "positions_hlanorth.txt").is_file():
        ap.print_help()
        return 0
    summary = run_calibration(args)
    print(json.dumps({
        "hla_north_27ch": summary["arrays"]["hla_north_27ch"],
        "combined_55ch": summary["arrays"]["combined_55ch"],
        "gpusonar_32ch_sim": summary["gpusonar_32ch_calibrated_sim"],
        "active_32ch_flank": summary["active_32ch_flank_beamspace_check"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
