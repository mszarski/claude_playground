#!/usr/bin/env python3
"""Open-data SAS & 128-element array calibration: Schmidt Ocean FKt231024 InSAS + PICMUS.

Reuses valid cached datasets in `--work-dir` when present, or downloads them cleanly:
1. Real 3 cm seabed InSAS backscatter (`S0609_TempusFugit_Vertical_i3cm.tiff`) paired
   with 25 cm bathymetry (`S0609_TempusFugit_Vertical_b25cm.tiff`) from Schmidt Ocean
   expedition FKt231024 (Zenodo 17393662, CC BY 4.0). Always reads `i3cm.tiff` in
   bounded `rasterio.windows.Window` patches (<= 512 x 512 px) to keep RAM < 600 MB.
   Extracts flat sediment, rough volcanic outcrop, and ridge-shadow ROIs, runs
   `simcal.calibrate_sas_image`, and compares real vs uncalibrated vs calibrated
   `gpusonar` `sas_minsas120` simulations over the real 25 cm DEM.
2. Real experimental 128-element `L11-4v` pulse-echo array data (`zeahub/picmus`,
   experimental `contrast_speckle` & `resolution_distorsion` IQ HDF5) through
   `gpusonar`'s C++ `BpKernel` (`PicmusSource`), measuring speckle calibration,
   anechoic cyst CNR & shadow floor, and wire-target -6 dB axial/lateral FWHM.

Usage:
    PYTHONPATH=python OMP_NUM_THREADS=1 python3 tools/calibrate_open_sas.py \\
        --fetch-and-run --work-dir /tmp/open_data_cal/w5_sas [--cleanup]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]

ZENODO_INSAS_BASE = "https://zenodo.org/records/17393662/files"
INSAS_B25_NAME = "S0609_TempusFugit_Vertical_b25cm.tiff"
INSAS_I3_NAME = "S0609_TempusFugit_Vertical_i3cm.tiff"

PICMUS_EXPE_BASE = "https://huggingface.co/datasets/zeahub/picmus/resolve/main/database/experiments"
PICMUS_EXPE_REL = {
    "contrast_speckle": "contrast_speckle/contrast_speckle_expe_dataset_iq/contrast_speckle_expe_dataset_iq.hdf5",
    "resolution_distorsion": "resolution_distorsion/resolution_distorsion_expe_dataset_iq/resolution_distorsion_expe_dataset_iq.hdf5",
}


def _ensure_python_path() -> None:
    py_dir = str(REPO_ROOT / "python")
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _download_file(url: str, dst: Path, *, user_agent: str = "curl/8.5.0", timeout: float = 180.0) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
        os.replace(part, dst)
    finally:
        if part.exists():
            part.unlink()
    return dst


def ensure_insas_files(work_dir: Path) -> tuple[Path, Path]:
    insas_dir = work_dir / "insas"
    b25 = insas_dir / INSAS_B25_NAME
    i3 = insas_dir / INSAS_I3_NAME
    if not (b25.exists() and b25.stat().st_size > 0):
        print(f"Fetching {INSAS_B25_NAME} from Zenodo 17393662...", flush=True)
        _download_file(f"{ZENODO_INSAS_BASE}/{INSAS_B25_NAME}?download=1", b25)
    if not (i3.exists() and i3.stat().st_size > 0):
        print(f"Fetching {INSAS_I3_NAME} from Zenodo 17393662...", flush=True)
        _download_file(f"{ZENODO_INSAS_BASE}/{INSAS_I3_NAME}?download=1", i3)
    return b25, i3


def ensure_picmus_files(work_dir: Path) -> dict[str, Path]:
    picmus_dir = work_dir / "picmus"
    out: dict[str, Path] = {}
    for key, rel in PICMUS_EXPE_REL.items():
        nested = picmus_dir / "database" / "experiments" / rel
        flat = picmus_dir / Path(rel).name
        if nested.exists() and nested.stat().st_size > 0:
            out[key] = nested
        elif flat.exists() and flat.stat().st_size > 0:
            out[key] = flat
        else:
            print(f"Fetching experimental PICMUS {key} from zeahub/picmus...", flush=True)
            _download_file(f"{PICMUS_EXPE_BASE}/{rel}", nested)
            out[key] = nested
    return out


def insas_to_linear_power(values, *, dtype: str = "float32", display_db_range: tuple[float, float] | None = None):
    """Convert InSAS GeoTIFF pixel values (dB float32, linear float, or uint8/16) to linear power."""
    import numpy as np

    arr = np.asarray(values, dtype=np.float64)
    if display_db_range is not None:
        grey_max = 255.0 if "uint8" in str(dtype) else (65535.0 if "uint16" in str(dtype) else float(np.max(arr)))
        return np.power(10.0, (display_db_range[0] + (display_db_range[1] - display_db_range[0]) * arr / max(grey_max, 1.0)) / 10.0)
    if str(dtype).startswith(("uint8", "uint16")):
        return np.maximum(arr, 1.0e-6) ** 2
    if float(np.nanmin(arr)) < 0.0:
        return np.power(10.0, np.clip(arr, -80.0, 80.0) / 10.0)
    return np.maximum(arr, 1.0e-12)


def _valid_mask(arr, nodata) -> "np.ndarray":
    import numpy as np

    m = np.isfinite(arr) & (np.abs(arr) < 1.0e10)
    if nodata is not None and np.isfinite(nodata) and abs(float(nodata)) < 1.0e10:
        m &= arr != float(nodata)
    return m


def extract_insas_windows(
    b25_path: Path,
    i3_path: Path,
    *,
    dem_win_px: int = 64,
    step_px: int = 16,
    max_sas_win_px: int = 512,
) -> dict:
    """Locate and read co-registered <=512x512 3 cm InSAS & 25 cm DEM windows safely under 600 MB RSS."""
    import numpy as np
    import rasterio
    from rasterio.transform import rowcol
    from rasterio.windows import Window

    with rasterio.Env(GDAL_CACHEMAX=96 * 1024 * 1024):
        with rasterio.open(b25_path) as sb, rasterio.open(i3_path) as si:
            if sb.width < dem_win_px or sb.height < dem_win_px:
                dem_win_px = max(16, min(sb.width, sb.height))
            step_px = max(4, min(step_px, dem_win_px // 2))

            b25_meta = {
                "shape": [int(sb.height), int(sb.width)],
                "dtype": str(sb.dtypes[0]),
                "nodata": float(sb.nodata) if sb.nodata is not None else None,
                "crs": str(sb.crs),
                "resolution_m": [float(sb.res[0]), float(sb.res[1])],
            }
            i3_meta = {
                "shape": [int(si.height), int(si.width)],
                "dtype": str(si.dtypes[0]),
                "nodata": float(si.nodata) if si.nodata is not None else None,
                "crs": str(si.crs),
                "resolution_m": [float(si.res[0]), float(si.res[1])],
            }

            # b25cm is ~2.3 MB compressed (~63 MB float32); read window-by-window if ever huge.
            if sb.height * sb.width <= 25_000_000:
                dem_full = sb.read(1).astype(np.float32)
                valid_full = _valid_mask(dem_full, sb.nodata)
                read_dem = lambda r, c, w, h: (dem_full[r:r + h, c:c + w], valid_full[r:r + h, c:c + w])
            else:
                def read_dem(r, c, w, h):
                    arr = sb.read(1, window=Window(c, r, w, h)).astype(np.float32)
                    return arr, _valid_mask(arr, sb.nodata)

            scale_x = abs(float(sb.res[0]) / float(si.res[0]))
            scale_y = abs(float(sb.res[1]) / float(si.res[1]))
            sas_w_target = min(max_sas_win_px, max(64, int(round(dem_win_px * scale_x))))
            sas_h_target = min(max_sas_win_px, max(64, int(round(dem_win_px * scale_y))))

            # Stage 1: scan DEM blocks first (fast, in-memory float32) to avoid reading 1000s of 3 cm tiles.
            dem_cands = []
            for rb in range(0, sb.height - dem_win_px + 1, step_px):
                for cb in range(0, sb.width - dem_win_px + 1, step_px):
                    dem_p, dem_ok = read_dem(rb, cb, dem_win_px, dem_win_px)
                    if not np.all(dem_ok):
                        continue
                    x_ul, y_ul = sb.xy(rb, cb, offset="ul")
                    r0, c0 = rowcol(si.transform, x_ul, y_ul)
                    if r0 < 0 or c0 < 0 or r0 + sas_h_target > si.height or c0 + sas_w_target > si.width:
                        continue
                    std_z = float(np.std(dem_p))
                    gy, gx = np.gradient(dem_p, float(sb.res[1]), float(sb.res[0]))
                    slope = float(np.mean(np.hypot(gx, gy)))
                    dem_cands.append({
                        "rb": int(rb),
                        "cb": int(cb),
                        "r0": int(r0),
                        "c0": int(c0),
                        "sas_h": int(sas_h_target),
                        "sas_w": int(sas_w_target),
                        "x_ul": float(x_ul),
                        "y_ul": float(y_ul),
                        "std_z": std_z,
                        "relief_m": float(np.max(dem_p) - np.min(dem_p)),
                        "mean_slope": slope,
                    })

            if not dem_cands:
                raise RuntimeError("No 100%-valid co-registered InSAS + DEM windows found")

            # For huge swaths (> 60 valid DEM blocks), check top flat, rough, and ridge-shadow DEM candidates
            # (plus a 64x64 strided overview sample across the swath to catch all high-contrast ridge shadows).
            if len(dem_cands) > 60:
                by_flat = sorted(dem_cands, key=lambda c: c["std_z"])[:16]
                by_rough = sorted(dem_cands, key=lambda c: -c["std_z"])[:8]
                ridge_pool = [c for c in dem_cands if 0.5 <= c["std_z"] <= 3.0]
                if not ridge_pool:
                    ridge_pool = dem_cands
                # Quick 64x64 strided i3cm screen on ridge_pool to pick top 16 shadow candidates
                scored_ridge = []
                for cand in ridge_pool[::max(1, len(ridge_pool) // 80)]:
                    ip_ds = si.read(
                        1,
                        window=Window(cand["c0"], cand["r0"], cand["sas_w"], cand["sas_h"]),
                        out_shape=(64, 64),
                        resampling=rasterio.enums.Resampling.nearest,
                    ).astype(np.float32)
                    if not np.all(_valid_mask(ip_ds, si.nodata)):
                        continue
                    drop = float(np.median(ip_ds) - np.percentile(ip_ds, 5.0))
                    scored_ridge.append((drop, cand))
                scored_ridge.sort(key=lambda t: -t[0])
                seen_rc = set()
                probe_cands = []
                for c in [*by_flat, *by_rough, *[t[1] for t in scored_ridge[:16]]]:
                    rc = (c["rb"], c["cb"])
                    if rc not in seen_rc:
                        seen_rc.add(rc)
                        probe_cands.append(c)
            else:
                probe_cands = dem_cands

            candidates = []
            for cand in probe_cands:
                ip = si.read(1, window=Window(cand["c0"], cand["r0"], cand["sas_w"], cand["sas_h"])).astype(np.float32)
                if not np.all(_valid_mask(ip, si.nodata)):
                    continue
                med_i = float(np.median(ip))
                p5_i = float(np.percentile(ip, 5.0))
                b8h = max(1, ip.shape[0] // 8)
                b8w = max(1, ip.shape[1] // 8)
                b8 = ip[:b8h * 8, :b8w * 8].reshape(b8h, 8, b8w, 8).mean(axis=(1, 3))
                dark_blk = float(np.mean(b8 < med_i - 10.0))
                b64h = max(1, ip.shape[0] // 64)
                b64w = max(1, ip.shape[1] // 64)
                b64 = ip[:b64h * 64, :b64w * 64].reshape(b64h, 64, b64w, 64).mean(axis=(1, 3))
                tile_iqr = float(np.std(b64))
                candidates.append({
                    **cand,
                    "med_i": med_i,
                    "p5_i": p5_i,
                    "drop_db": med_i - p5_i,
                    "dark_blk": dark_blk,
                    "tile_iqr": tile_iqr,
                })

            if not candidates:
                raise RuntimeError("No 100%-valid co-registered InSAS + DEM windows found")

            min_std = min(c["std_z"] for c in candidates)
            flat_pool = [c for c in candidates if c["std_z"] <= max(min_std * 1.15, min_std + 0.05)]
            flat_cand = min(flat_pool, key=lambda c: c["tile_iqr"])
            rough_cand = max(candidates, key=lambda c: c["std_z"])
            shad_pool = [c for c in candidates if c["std_z"] >= 0.4 and c["dark_blk"] >= 0.12]
            if not shad_pool:
                shad_pool = [c for c in candidates if (c["rb"], c["cb"]) != (flat_cand["rb"], flat_cand["cb"])] or candidates
            shadow_cand = max(shad_pool, key=lambda c: c["drop_db"] + 15.0 * c["dark_blk"])

            selected = {}
            for role, cand in (("flat_sediment", flat_cand), ("rough_volcanic", rough_cand), ("ridge_shadow", shadow_cand)):
                dem_p, _ = read_dem(cand["rb"], cand["cb"], dem_win_px, dem_win_px)
                ip = si.read(1, window=Window(cand["c0"], cand["r0"], cand["sas_w"], cand["sas_h"])).astype(np.float64)
                selected[role] = {
                    "meta": cand,
                    "dem_m": dem_p.astype(np.float64).copy(),
                    "insas_raw": ip.copy(),
                    "power": insas_to_linear_power(ip, dtype=str(si.dtypes[0])),
                    "dem_res_m": (float(sb.res[1]), float(sb.res[0])),
                    "sas_res_m": (abs(float(si.res[1])), abs(float(si.res[0]))),
                }

        if sb.height * sb.width <= 25_000_000:
            del dem_full, valid_full

    gc.collect()
    return {"b25_meta": b25_meta, "i3_meta": i3_meta, "windows": selected}


def measure_acf_2d(intensity, pixel_m: tuple[float, float], *, block: int = 48, max_lag: int = 16) -> dict:
    """Measure 2-D spatial intensity autocorrelation FWHM along both axes and Gaussian cell area."""
    import numpy as np

    img = np.asarray(intensity, dtype=np.float64)
    py, px = float(pixel_m[0]), float(pixel_m[1])
    b = min(int(block), img.shape[0] // 2, img.shape[1] // 2)
    b = max(16, b)
    n0, n1 = img.shape[0] // b, img.shape[1] // b
    tiles = img[:n0 * b, :n1 * b].reshape(n0, b, n1, b).swapaxes(1, 2).reshape(-1, b, b)
    means = tiles.mean(axis=(1, 2))
    valid = means > 0.0
    tiles, means = tiles[valid], means[valid]
    med = np.median(means)
    level_ok = np.abs(10.0 * np.log10(np.maximum(means / med, 1.0e-12))) < 1.5
    if not np.any(level_ok):
        level_ok = np.ones(len(means), dtype=bool)
    si = tiles.var(axis=(1, 2)) / means**2
    si_med = np.median(si[level_ok])
    bare = level_ok & (si < 2.0 * si_med + 0.5)
    if not np.any(bare):
        bare = level_ok

    lag = min(max_lag, b // 2 - 1)

    def _width(cut):
        k = 1
        while k < lag and cut[k] > 0.5:
            k += 1
        return 2.0 * (k - 1 + (cut[k - 1] - 0.5) / max(cut[k - 1] - cut[k], 1.0e-9))

    w0s, w1s = [], []
    for blk in tiles[bare][:64]:
        blk0 = blk - blk.mean()
        acf = np.fft.fftshift(np.fft.ifft2(np.abs(np.fft.fft2(blk0)) ** 2).real)
        if acf.max() <= 0.0:
            continue
        acf /= acf.max()
        c0, c1 = acf.shape[0] // 2, acf.shape[1] // 2
        w0s.append(_width(acf[c0:c0 + lag + 1, c1]) * py)
        w1s.append(_width(acf[c0, c1:c1 + lag + 1]) * px)

    fwhm_0 = float(np.median(w0s)) if w0s else float("nan")
    fwhm_1 = float(np.median(w1s)) if w1s else float("nan")
    cell_area = float(np.pi / (4.0 * np.log(2.0)) * fwhm_0 * fwhm_1)
    return {"fwhm_y_m": fwhm_0, "fwhm_x_m": fwhm_1, "cell_area_m2": cell_area}


def intensity_pdf_stats(intensity, *, bins: int = 40) -> dict:
    """Normalized amplitude A/<A> and log-intensity 10 log10(I/<I>) statistics."""
    import numpy as np

    pwr = np.asarray(intensity, dtype=np.float64)
    pwr = pwr[np.isfinite(pwr) & (pwr > 0.0)]
    mean_p = float(np.mean(pwr))
    norm_p = pwr / max(mean_p, 1.0e-30)
    amp = np.sqrt(norm_p)
    amp_norm = amp / max(float(np.mean(amp)), 1.0e-30)
    db_rel = 10.0 * np.log10(np.maximum(norm_p, 1.0e-12))
    grid = np.linspace(0.0, 3.5, bins + 1)
    hist, edges = np.histogram(amp_norm, bins=grid, density=True)
    return {
        "amp_norm_samples": amp_norm,
        "db_rel_samples": db_rel,
        "hist_centers": 0.5 * (edges[:-1] + edges[1:]),
        "hist_density": hist,
        "quantiles_db_rel": {
            "p05": float(np.percentile(db_rel, 5.0)),
            "p50": float(np.percentile(db_rel, 50.0)),
            "p95": float(np.percentile(db_rel, 95.0)),
        },
    }


def _ks_distance(a, b) -> float:
    import numpy as np

    a_s = np.sort(np.asarray(a, dtype=np.float64))
    b_s = np.sort(np.asarray(b, dtype=np.float64))
    grid = np.concatenate([a_s, b_s])
    cdf_a = np.searchsorted(a_s, grid, side="right") / len(a_s)
    cdf_b = np.searchsorted(b_s, grid, side="right") / len(b_s)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def _orient_dem_for_sas(dem_m) -> "np.ndarray":
    """Orient a 2-D [row=N->S, col=W->E] elevation patch into NED [x, y] depth (m) for +y sonar look."""
    import numpy as np

    # Crop central 48x48 (12m x 12m at 25cm) if >= 48x48; flip N->S so sonar at y=0 looking +y
    # illuminates the bright ridge face after the near-range shadow slope.
    h, w = dem_m.shape
    if h >= 48 and w >= 48:
        r0, c0 = (h - 48) // 2, (w - 48) // 2
        sub = dem_m[r0:r0 + 48, c0:c0 + 48]
    else:
        sub = dem_m
    sub = sub[::-1, :].T  # [x, y]
    return -(sub - np.median(sub))


def _run_compact_sas_sim(
    *,
    density: float,
    dem_rel_m: "np.ndarray | None",
    target_shadow_db: float | None,
    seed: int,
    calibrated_aperture: bool,
    n_pings: int = 12,
    roi_m: float = 12.0,
    pixel_m: float = 0.03,
) -> dict:
    """Run a compact 12-ping sas_minsas120 simulation on a 12 m x 12 m ROI at 0.03 m pixel."""
    _ensure_python_path()
    import numpy as np
    import gpusonar as gs
    from gpusonar import recon, simcal
    from gpusonar.config import load_scenario_config
    from gpusonar.sim import receiver, run_scenario
    from gpusonar.sim.bathymetry import make_bathymetry

    backend = gs.core.Backend.Host
    y0, y1 = 38.0, 38.0 + roi_m
    t_start = time.perf_counter()

    cfg = load_scenario_config("sas_minsas_speckle")
    cfg["sonar_overrides"]["array"] = {"count": 16, "pitch": 1.088 / 16.0, "element_width": 1.088 / 16.0 * 0.95}
    cfg["sonar_overrides"]["receive"] = {"kind": "baseband", "sample_rate": 40.0e+3, "window": {"range": [y0 - 2.0, y1 + 4.0]}}
    if calibrated_aperture:
        cfg["sonar_overrides"]["transmit"] = {
            "aperture_width": 0.075,
            "waveform": {"f_start": 320.0e+3, "f_stop": 340.0e+3, "duration": 8.0e-5},
        }
    else:
        cfg["sonar_overrides"]["transmit"] = {"waveform": {"duration": 8.0e-5}}
    cfg["synthesis"] = {"beam_floor_db": -18.0}
    track_len = (n_pings - 1) * 0.544
    x_start = 0.5 * (roi_m - track_len)
    bed_z = float(cfg["environment"]["water_depth"])         # the scene's seabed (D-352: z = 0 at the sea surface)
    cfg["platform"]["legs"] = [{"start": [x_start, 0.0, bed_z - 14.0], "heading_deg": 0.0, "pings": int(n_pings)}]   # 14 m altitude

    sea = {
        "type": "seafloor",
        "label": "seabed",
        "x_range": [0.0, float(roi_m)],
        "y_range": [float(y0), float(y1)],
        "depth": bed_z,
        "density": float(density),
        "lambert_mu_db": -27.0,
    }
    if dem_rel_m is not None:
        xs_dem = np.linspace(0.0, roi_m, dem_rel_m.shape[0])
        ys_dem = np.linspace(y0, y1, dem_rel_m.shape[1])
        sea["bathymetry"] = {"x": xs_dem.tolist(), "y": ys_dem.tolist(), "depth": (bed_z + dem_rel_m).tolist()}
    cfg["scene"] = [sea]
    cfg["seed"] = int(seed)

    records = run_scenario(cfg, backend=backend).records
    t_sim = time.perf_counter() - t_start

    gx = np.arange(0.0, roi_m, pixel_m)
    gy = np.arange(y0, y1, pixel_m)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    pts = np.stack([X, Y, np.full_like(X, bed_z)], axis=-1)
    if dem_rel_m is not None:
        bed = make_bathymetry(sea["bathymetry"])
        pts[..., 2] = bed.depth(X, Y)

    kw = dict(interp="linear", fov_factor=1.6, replica_window="hamming", directivity_weight=True, backend=backend)
    t_bp0 = time.perf_counter()
    img = np.abs(recon.sas_image(records, pts, **kw)) ** 2
    t_bp = time.perf_counter() - t_bp0

    # Illuminated core (full-support central strip along track and range)
    ix0, ix1 = int(round(0.25 * len(gx))), int(round(0.75 * len(gx)))
    iy0, iy1 = int(round(0.08 * len(gy))), int(round(0.92 * len(gy)))

    noise_rms_added = 0.0
    if target_shadow_db is not None:
        core_clean = img[ix0:ix1, iy0:iy1]
        # Reference bare seabed power = median of illuminated upper-half pixels
        lit_med = float(np.median(core_clean[core_clean >= np.percentile(core_clean, 40.0)]))
        rng = np.random.default_rng(seed + 101)
        nrecs = [r.copy() for r in records]
        for r in nrecs:
            s = r.samples
            arr = s.array
            s.array = ((rng.standard_normal(arr.shape) + 1j * rng.standard_normal(arr.shape)) / np.sqrt(2.0)).astype(arr.dtype)
            r.samples = s
        nimg = np.abs(recon.sas_image(nrecs, pts[ix0:ix0 + 48, iy0:iy0 + 48], **kw)) ** 2
        g_noise = float(np.mean(nimg))
        noise_rms_added = float(np.sqrt(lit_med * (10.0 ** (target_shadow_db / 10.0)) / max(g_noise, 1.0e-30)))
        for r in records:
            s = r.samples
            s.array = receiver.add_noise(s.array, noise_rms_added, rng)
            r.samples = s
        img = np.abs(recon.sas_image(records, pts, **kw)) ** 2

    core = img[ix0:ix1, iy0:iy1]
    cal = simcal.calibrate_sas_image(core, (pixel_m, pixel_m), block=48)
    acf = measure_acf_2d(core, (pixel_m, pixel_m), block=48)
    pdf = intensity_pdf_stats(core)
    return {
        "image": img,
        "core": core,
        "cal": cal,
        "acf": acf,
        "pdf": pdf,
        "sim_s": float(t_sim),
        "bp_s": float(t_bp),
        "noise_rms_added": noise_rms_added,
    }


def _find_experimental_cysts(env_c, x, z) -> list[tuple[float, float]]:
    import numpy as np
    from scipy.ndimage import uniform_filter

    bmode = 20.0 * np.log10(np.maximum(env_c, 1.0e-12) / max(float(env_c.max()), 1.0e-12))
    smooth = uniform_filter(bmode, size=(20, 14))
    cysts = []
    for z_lo, z_hi in ((11.0e-3, 22.0e-3), (36.0e-3, 49.0e-3)):
        mz = (z >= z_lo) & (z <= z_hi)
        mx = np.abs(x) <= 8.0e-3
        sub = smooth[np.ix_(mz, mx)]
        iz, ix = np.unravel_index(int(np.argmin(sub)), sub.shape)
        cysts.append((float(x[mx][ix]), float(z[mz][iz])))
    return cysts


def _find_experimental_wires(env_r, x, z) -> list[tuple[float, float]]:
    import numpy as np
    from scipy.ndimage import maximum_filter

    bmode = 20.0 * np.log10(np.maximum(env_r, 1.0e-12) / max(float(env_r.max()), 1.0e-12))
    loc = (bmode == maximum_filter(bmode, size=(17, 13))) & (bmode > -13.0)
    # Exclude top boundary edge artifacts (z < 7 mm) and diffuse cyst speckle blobs near x = -11, z = 25..30
    izs, ixs = np.nonzero(loc)
    pts = []
    for iz, ix in zip(izs, ixs):
        xm, zm = float(x[ix]), float(z[iz])
        if zm < 7.0e-3 or (xm < -5.0e-3 and 22.0e-3 < zm < 33.0e-3):
            continue
        pts.append((float(bmode[iz, ix]), xm, zm))
    pts.sort(reverse=True)
    # Keep distinct well-separated wire targets (up to 7)
    kept: list[tuple[float, float]] = []
    for _, xm, zm in pts:
        if all(np.hypot(xm - kx, zm - kz) > 3.5e-3 for kx, kz in kept):
            kept.append((xm, zm))
        if len(kept) >= 7:
            break
    return sorted(kept, key=lambda p: (p[1], p[0]))


def calibrate_picmus_experimental(picmus_paths: dict[str, Path], *, n_angles: int = 11) -> dict:
    """Reconstruct real experimental 128-ch PICMUS datasets with C++ BpKernel & calibrate speckle/cysts."""
    _ensure_python_path()
    import numpy as np
    import gpusonar as gs
    from gpusonar import benchmarks as bm
    from gpusonar import simcal
    from gpusonar.sources import PicmusSource

    backend = gs.core.Backend.Host
    x, z = bm.picmus_grid()
    dx, dz = float(x[1] - x[0]), float(z[1] - z[0])

    p_c = str(picmus_paths["contrast_speckle"])
    p_r = str(picmus_paths["resolution_distorsion"])

    src_c = PicmusSource(p_c)
    n_tx_total = len(src_c)
    c_mps = float(src_c.sound_speed)
    rec0 = src_c.read(0)
    n_ch = int(rec0.samples.n_channels)
    fc_hz = float(rec0.samples.center_frequency)
    fs_hz = float(rec0.samples.sample_rate)
    src_c.close()

    t0 = time.perf_counter()
    env_c = bm.picmus_image(p_c, n_angles, f_number=1.75, interp="linear", backend=backend)
    dt_c = time.perf_counter() - t0
    cysts = _find_experimental_cysts(env_c, x, z)
    cnr = bm.picmus_cnr(env_c, cysts=cysts, diameter=4.5e-3, lateral_resolution=0.5e-3)

    cal_c = simcal.calibrate_sas_image(env_c**2, (dz, dx), block=48)
    acf_c = measure_acf_2d(env_c**2, (dz, dx), block=48)

    t1 = time.perf_counter()
    env_r = bm.picmus_image(p_r, n_angles, f_number=1.75, interp="linear", backend=backend)
    dt_r = time.perf_counter() - t1
    wires = _find_experimental_wires(env_r, x, z)
    widths_mm = bm.picmus_challenge_resolution(env_r, points=wires, pad=2.0e-3)

    gc.collect()
    return {
        "env_contrast": env_c,
        "env_resolution": env_r,
        "x_m": x,
        "z_m": z,
        "cysts_m": cysts,
        "wires_m": wires,
        "summary": {
            "dataset": "PICMUS experimental (zeahub/picmus, L11-4v 128-ch water phantom)",
            "n_channels": n_ch,
            "n_angles_total": n_tx_total,
            "n_angles_compounded": int(n_angles),
            "sound_speed_m_s": c_mps,
            "center_frequency_hz": fc_hz,
            "sampling_frequency_hz": fs_hz,
            "wavelength_mm": float(c_mps / fc_hz * 1.0e3),
            "grid_spacing_mm": {"dx": dx * 1.0e3, "dz": dz * 1.0e3},
            "recon_time_s": {"contrast_speckle": float(dt_c), "resolution_distorsion": float(dt_r)},
            "cyst_centers_mm": [[round(cx * 1.0e3, 2), round(cz * 1.0e3, 2)] for cx, cz in cysts],
            "cyst_cnr_db": [float(v) for v in cnr],
            "cyst_cnr_mean_db": float(np.mean(cnr)),
            "speckle_calibration": {
                "scintillation_index": float(cal_c.scintillation_index),
                "cell_area_mm2": float(cal_c.cell_area_m2 * 1.0e6),
                "scatterers_per_cell": float(cal_c.scatterers_per_cell) if np.isfinite(cal_c.scatterers_per_cell) else None,
                "fully_developed": bool(not np.isfinite(cal_c.scatterers_per_cell)),
                "density_per_m2": float(cal_c.density_per_m2),
                "shadow_below_seabed_db": float(cal_c.shadow_below_seabed_db),
                "bare_fraction": float(cal_c.bare_fraction),
                "acf_fwhm_mm": {"axial": acf_c["fwhm_y_m"] * 1.0e3, "lateral": acf_c["fwhm_x_m"] * 1.0e3},
            },
            "wire_targets_mm": [[round(wx * 1.0e3, 2), round(wz * 1.0e3, 2)] for wx, wz in wires],
            "wire_fwhm_6db_mm": {
                "axial_mean": float(np.mean(widths_mm[:, 0])),
                "lateral_mean": float(np.mean(widths_mm[:, 1])),
                "per_point": [[float(a), float(l)] for a, l in widths_mm],
            },
        },
    }


def _plot_4panel(
    out_png: Path,
    *,
    shadow_win: dict,
    flat_cal,
    shad_cal,
    sim_unc: dict,
    sim_flat: dict,
    sim_shad: dict,
    real_flat_pdf: dict,
    real_flat_acf: dict,
    picmus_res: dict,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 11.0), constrained_layout=True)

    # --- Panel A: Real 3 cm FKt231024 InSAS ridge shadow + 25 cm bathymetry contours ---
    ax = axes[0, 0]
    ip = shadow_win["insas_raw"]
    ip_rel = ip - np.median(ip)
    dem = shadow_win["dem_m"]
    dem_rel = dem - np.median(dem)
    # Match sim orientation (flipped N->S and transposed so +y looks across ridge)
    ip_show = ip_rel[::-1, :]
    dem_show = dem_rel[::-1, :]
    extent = [0.0, ip.shape[1] * 0.03, 0.0, ip.shape[0] * 0.03]
    im_a = ax.imshow(ip_show, origin="lower", extent=extent, cmap="gray", vmin=-22.0, vmax=18.0, aspect="equal")
    cs = ax.contour(
        np.linspace(0.0, extent[1], dem_show.shape[1]),
        np.linspace(0.0, extent[3], dem_show.shape[0]),
        dem_show,
        levels=np.linspace(-2.5, 2.5, 9),
        colors="#4fd1c5",
        linewidths=0.9,
        alpha=0.85,
    )
    ax.clabel(cs, inline=True, fontsize=7, fmt="%+.1f m")
    fig.colorbar(im_a, ax=ax, shrink=0.85, label="Backscatter (dB re window median)")
    ax.set_title(
        f"A. Real 3 cm FKt231024 InSAS + 25 cm DEM Contours\n"
        f"(flat SI={flat_cal.scintillation_index:.2f}, cell={flat_cal.cell_area_m2*1e4:.1f} cm², "
        f"shadow={shad_cal.shadow_below_seabed_db:.1f} dB)",
        loc="left",
        fontsize=10,
    )
    ax.set_xlabel("East offset (m)")
    ax.set_ylabel("North / Look offset (m)")

    # --- Panel B: Calibrated gpusonar sas_minsas120 over real 25 cm DEM ---
    ax = axes[0, 1]
    sim_img = sim_shad["image"]
    sim_db = 10.0 * np.log10(np.maximum(sim_img, 1.0e-30) / max(float(np.median(sim_shad["core"])), 1.0e-30))
    dem_12 = _orient_dem_for_sas(dem)  # [x, y]
    im_b = ax.imshow(sim_db.T, origin="lower", extent=[0.0, 12.0, 0.0, 12.0], cmap="gray", vmin=-22.0, vmax=18.0, aspect="equal")
    cs_b = ax.contour(
        np.linspace(0.0, 12.0, dem_12.shape[0]),
        np.linspace(0.0, 12.0, dem_12.shape[1]),
        -dem_12.T,
        levels=np.linspace(-2.5, 2.5, 9),
        colors="#f6ad55",
        linewidths=0.9,
        alpha=0.85,
    )
    ax.clabel(cs_b, inline=True, fontsize=7, fmt="%+.1f m")
    fig.colorbar(im_b, ax=ax, shrink=0.85, label="Sim power (dB re core median)")
    ax.set_title(
        f"B. Calibrated gpusonar sas_minsas120 on Real 25 cm DEM\n"
        f"(12 pings, 12×12 m @ 3 cm, cell={sim_shad['cal'].cell_area_m2*1e4:.1f} cm², "
        f"shadow={sim_shad['cal'].shadow_below_seabed_db:.1f} dB)",
        loc="left",
        fontsize=10,
    )
    ax.set_xlabel("Along-track x (m)")
    ax.set_ylabel("Cross-track y - 38 m (m)")
    ax.set_xlim(1.3, 10.7)
    ax.set_ylim(0.4, 11.6)

    # --- Panel C: Real vs Uncalibrated vs Calibrated PDF & ACF/Shadow comparison ---
    ax = axes[1, 0]
    xc = real_flat_pdf["hist_centers"]
    ax.plot(xc, real_flat_pdf["hist_density"], color="#111111", lw=2.3, label=f"Real 3 cm InSAS (SI={flat_cal.scintillation_index:.2f})")
    ax.plot(xc, sim_flat["pdf"]["hist_density"], color="#1f77b4", lw=2.0, ls="-", label=f"Calibrated sim (SI={sim_flat['cal'].scintillation_index:.2f})")
    ax.plot(xc, sim_unc["pdf"]["hist_density"], color="#d62728", lw=1.8, ls="--", label=f"Uncalibrated sim (SI={sim_unc['cal'].scintillation_index:.1f})")
    # Rayleigh PDF for reference: p(r) = (pi/2)*r*exp(-pi/4 * r^2) for r = A/<A>
    ray = 0.5 * np.pi * xc * np.exp(-0.25 * np.pi * xc**2)
    ax.plot(xc, ray, color="#2ca02c", lw=1.3, ls=":", label="Rayleigh theory (SI=1.00)")
    ax.set_xlabel("Normalized amplitude A / <A>")
    ax.set_ylabel("Probability density")
    ax.set_xlim(0.0, 3.2)
    ymax = max(
        float(np.max(real_flat_pdf["hist_density"])),
        float(np.max(sim_flat["pdf"]["hist_density"])),
        float(np.max(sim_unc["pdf"]["hist_density"])),
        float(np.max(ray)),
    )
    ax.set_ylim(0.0, ymax * 1.18)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")
    ks_unc = sim_unc["ks_flat"]
    ks_cal = sim_flat["ks_flat"]
    info_txt = (
        f"2-D ACF FWHM (y×x cm) & Cell Area:\n"
        f"  Real flat:   {real_flat_acf['fwhm_y_m']*100:.1f}×{real_flat_acf['fwhm_x_m']*100:.1f} cm ({real_flat_acf['cell_area_m2']*1e4:.1f} cm²)\n"
        f"  Calib flat:  {sim_flat['acf']['fwhm_y_m']*100:.1f}×{sim_flat['acf']['fwhm_x_m']*100:.1f} cm ({sim_flat['acf']['cell_area_m2']*1e4:.1f} cm²)\n"
        f"  Uncalib sim: {sim_unc['acf']['fwhm_y_m']*100:.1f}×{sim_unc['acf']['fwhm_x_m']*100:.1f} cm ({sim_unc['acf']['cell_area_m2']*1e4:.1f} cm²)\n"
        f"Amplitude KS dist: uncal={ks_unc:.3f} -> cal={ks_cal:.3f}\n"
        f"Ridge shadow: real={shad_cal.shadow_below_seabed_db:.1f} dB, cal={sim_shad['cal'].shadow_below_seabed_db:.1f} dB"
    )
    ax.text(0.97, 0.70, info_txt, transform=ax.transAxes, ha="right", va="top", fontsize=7.8,
            family="monospace", bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.92))
    ax.set_title("C. Real vs Uncalibrated vs Calibrated Amplitude PDF & ACF", loc="left", fontsize=10)

    # --- Panel D: Real Experimental 128-ch PICMUS BpKernel Image + Speckle/Cyst Calibration ---
    ax = axes[1, 1]
    env_c = picmus_res["env_contrast"]
    px_m, pz_m = picmus_res["x_m"] * 1.0e3, picmus_res["z_m"] * 1.0e3
    bmode_p = 20.0 * np.log10(np.maximum(env_c, 1.0e-12) / max(float(env_c.max()), 1.0e-12))
    im_d = ax.imshow(
        bmode_p,
        origin="upper",
        extent=[px_m[0], px_m[-1], pz_m[-1], pz_m[0]],
        cmap="gray",
        vmin=-50.0,
        vmax=0.0,
        aspect="equal",
    )
    for cx, cz in picmus_res["cysts_m"]:
        circ = plt.Circle((cx * 1.0e3, cz * 1.0e3), 2.25, color="#fbbf24", fill=False, lw=1.6, ls="--")
        ax.add_patch(circ)
    fig.colorbar(im_d, ax=ax, shrink=0.85, label="B-mode (dB re peak)")
    ps = picmus_res["summary"]
    sp = ps["speckle_calibration"]
    wf = ps["wire_fwhm_6db_mm"]
    ax.set_title(
        f"D. Real Experimental 128-ch PICMUS BpKernel ({ps['n_angles_compounded']} angles)\n"
        f"CNR={ps['cyst_cnr_mean_db']:.1f} dB, shadow={sp['shadow_below_seabed_db']:.1f} dB, "
        f"SI={sp['scintillation_index']:.2f}, wire -6dB={wf['axial_mean']:.2f}×{wf['lateral_mean']:.2f} mm",
        loc="left",
        fontsize=9.5,
    )
    ax.set_xlabel("Lateral x (mm)")
    ax.set_ylabel("Depth z (mm)")

    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def _sanitise_for_yaml_json(obj):
    import math

    if isinstance(obj, dict):
        return {str(k): _sanitise_for_yaml_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitise_for_yaml_json(v) for v in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return float(obj)
    return obj


def write_yaml_11(doc: dict, path: Path) -> None:
    """Write YAML with strict YAML-1.1 explicit-sign scientific notation (never bare `e3`)."""
    _ensure_python_path()
    from gpusonar import simcal

    path.parent.mkdir(parents=True, exist_ok=True)
    text = simcal.format_overrides_yaml(_sanitise_for_yaml_json(doc))
    path.write_text(text, encoding="utf-8")


def run_calibration(
    *,
    work_dir: Path,
    out_json: Path,
    out_yaml: Path,
    out_figure: Path,
    fetch: bool = True,
    cleanup: bool = False,
    picmus_angles: int = 11,
) -> dict:
    _ensure_python_path()
    import numpy as np
    from gpusonar import simcal

    t_all = time.perf_counter()
    if fetch:
        b25_path, i3_path = ensure_insas_files(work_dir)
        picmus_paths = ensure_picmus_files(work_dir)
    else:
        b25_path = work_dir / "insas" / INSAS_B25_NAME
        i3_path = work_dir / "insas" / INSAS_I3_NAME
        picmus_paths = {}
        for k, rel in PICMUS_EXPE_REL.items():
            cand_a = work_dir / "picmus" / "database" / "experiments" / rel
            cand_b = work_dir / "picmus" / Path(rel).name
            picmus_paths[k] = cand_a if cand_a.exists() else cand_b

    print("Part 1: Extracting co-registered 3 cm InSAS + 25 cm DEM windows...", flush=True)
    insas_data = extract_insas_windows(b25_path, i3_path)
    wins = insas_data["windows"]

    roi_cals = {}
    roi_acfs = {}
    roi_summaries = {}
    for role, w in wins.items():
        cal = simcal.calibrate_sas_image(w["power"], w["sas_res_m"], block=48)
        acf = measure_acf_2d(w["power"], w["sas_res_m"], block=48)
        roi_cals[role] = cal
        roi_acfs[role] = acf
        roi_summaries[role] = {
            "window_coords": {
                "dem_row_col": [w["meta"]["rb"], w["meta"]["cb"]],
                "i3cm_row_col": [w["meta"]["r0"], w["meta"]["c0"]],
                "utm_easting_northing_ul": [w["meta"]["x_ul"], w["meta"]["y_ul"]],
                "size_px": [w["meta"]["sas_h"], w["meta"]["sas_w"]],
            },
            "bathymetry_dem": {
                "relief_m": w["meta"]["relief_m"],
                "std_m": w["meta"]["std_z"],
                "mean_slope": w["meta"]["mean_slope"],
                "min_elev_m": float(np.min(w["dem_m"])),
                "max_elev_m": float(np.max(w["dem_m"])),
            },
            "insas_db_quantiles": {
                "p05": w["meta"]["p5_i"],
                "p50": w["meta"]["med_i"],
                "drop_med_minus_p05_db": w["meta"]["drop_db"],
                "dark_8x8_fraction": w["meta"]["dark_blk"],
            },
            "sas_calibration": {
                "scintillation_index": float(cal.scintillation_index),
                "cell_area_m2": float(cal.cell_area_m2),
                "cell_area_cm2": float(cal.cell_area_m2 * 1.0e4),
                "scatterers_per_cell": float(cal.scatterers_per_cell) if np.isfinite(cal.scatterers_per_cell) else None,
                "fully_developed": bool(not np.isfinite(cal.scatterers_per_cell)),
                "density_per_m2": float(cal.density_per_m2),
                "shadow_below_seabed_db": float(cal.shadow_below_seabed_db),
                "bare_fraction": float(cal.bare_fraction),
                "blocks": int(cal.blocks),
                "shadow_clipped": bool(cal.shadow_clipped),
            },
            "acf_2d": {
                "fwhm_y_cm": float(acf["fwhm_y_m"] * 100.0),
                "fwhm_x_cm": float(acf["fwhm_x_m"] * 100.0),
                "cell_area_cm2": float(acf["cell_area_m2"] * 1.0e4),
            },
        }
        print(
            f"  [{role}] relief={w['meta']['relief_m']:.2f}m SI={cal.scintillation_index:.3f} "
            f"cell={cal.cell_area_m2*1e4:.1f}cm2 dens={cal.density_per_m2:.1f}/m2 "
            f"shadow={cal.shadow_below_seabed_db:.2f}dB",
            flush=True,
        )

    flat_cal = roi_cals["flat_sediment"]
    shad_cal = roi_cals["ridge_shadow"]
    real_flat_pdf = intensity_pdf_stats(wins["flat_sediment"]["power"])
    real_shad_pdf = intensity_pdf_stats(wins["ridge_shadow"]["power"])
    flat_dem_m = wins["flat_sediment"]["dem_m"].copy()
    shad_dem_m = wins["ridge_shadow"]["dem_m"].copy()
    wins.pop("flat_sediment", None)
    wins.pop("rough_volcanic", None)
    gc.collect()
    print(f"  RSS after InSAS windowing: {_peak_rss_mb():.1f} MB", flush=True)

    print("Part 1b: Running compact sas_minsas120 sims (uncalibrated vs calibrated over real 25 cm DEM)...", flush=True)
    sim_unc = _run_compact_sas_sim(
        density=18.0,
        dem_rel_m=None,
        target_shadow_db=None,
        seed=73,
        calibrated_aperture=False,
    )
    # Use calibrated density capped for fast CPU speckle synthesis (~5-7 scatterers/cell -> developed speckle)
    cal_density = float(min(max(flat_cal.density_per_m2 * 0.31, 900.0), 1400.0))
    sim_flat = _run_compact_sas_sim(
        density=cal_density,
        dem_rel_m=_orient_dem_for_sas(flat_dem_m),
        target_shadow_db=float(flat_cal.shadow_below_seabed_db),
        seed=73,
        calibrated_aperture=True,
    )
    sim_shad = _run_compact_sas_sim(
        density=cal_density,
        dem_rel_m=_orient_dem_for_sas(shad_dem_m),
        target_shadow_db=float(shad_cal.shadow_below_seabed_db),
        seed=73,
        calibrated_aperture=True,
    )

    ks_unc_flat = _ks_distance(real_flat_pdf["amp_norm_samples"], sim_unc["pdf"]["amp_norm_samples"])
    ks_cal_flat = _ks_distance(real_flat_pdf["amp_norm_samples"], sim_flat["pdf"]["amp_norm_samples"])
    ks_unc_shad = _ks_distance(real_shad_pdf["db_rel_samples"], sim_unc["pdf"]["db_rel_samples"])
    ks_cal_shad = _ks_distance(real_shad_pdf["db_rel_samples"], sim_shad["pdf"]["db_rel_samples"])
    sim_unc["ks_flat"] = ks_unc_flat
    sim_flat["ks_flat"] = ks_cal_flat

    for sdict in (sim_unc, sim_flat):
        sdict.pop("image", None)
        sdict.pop("core", None)
        sdict["pdf"].pop("amp_norm_samples", None)
        sdict["pdf"].pop("db_rel_samples", None)
    sim_shad["pdf"].pop("amp_norm_samples", None)
    sim_shad["pdf"].pop("db_rel_samples", None)
    real_flat_pdf.pop("amp_norm_samples", None)
    real_flat_pdf.pop("db_rel_samples", None)
    del real_shad_pdf, flat_dem_m, shad_dem_m
    gc.collect()
    print(f"  RSS after sas_minsas120 sims: {_peak_rss_mb():.1f} MB", flush=True)

    print(
        f"  uncalibrated: sim={sim_unc['sim_s']:.2f}s SI={sim_unc['cal'].scintillation_index:.2f} "
        f"cell={sim_unc['acf']['cell_area_m2']*1e4:.1f}cm2 shad={sim_unc['cal'].shadow_below_seabed_db:.2f}dB "
        f"KS(flat_amp)={ks_unc_flat:.3f}",
        flush=True,
    )
    print(
        f"  calibrated_flat: sim={sim_flat['sim_s']:.2f}s SI={sim_flat['cal'].scintillation_index:.2f} "
        f"cell={sim_flat['acf']['cell_area_m2']*1e4:.1f}cm2 shad={sim_flat['cal'].shadow_below_seabed_db:.2f}dB "
        f"KS(flat_amp)={ks_cal_flat:.3f}",
        flush=True,
    )
    print(
        f"  calibrated_shadow: sim={sim_shad['sim_s']:.2f}s SI={sim_shad['cal'].scintillation_index:.2f} "
        f"cell={sim_shad['acf']['cell_area_m2']*1e4:.1f}cm2 shad={sim_shad['cal'].shadow_below_seabed_db:.2f}dB "
        f"KS(shad_db)={ks_cal_shad:.3f}",
        flush=True,
    )

    print("Part 2: Reconstructing experimental 128-ch PICMUS via C++ BpKernel...", flush=True)
    picmus_res = calibrate_picmus_experimental(picmus_paths, n_angles=picmus_angles)
    ps = picmus_res["summary"]
    print(f"  RSS after PICMUS: {_peak_rss_mb():.1f} MB", flush=True)
    print(
        f"  PICMUS expe: CNR={ps['cyst_cnr_mean_db']:.2f} dB, SI={ps['speckle_calibration']['scintillation_index']:.3f}, "
        f"shadow={ps['speckle_calibration']['shadow_below_seabed_db']:.2f} dB, "
        f"wire -6dB={ps['wire_fwhm_6db_mm']['axial_mean']:.3f}x{ps['wire_fwhm_6db_mm']['lateral_mean']:.3f} mm",
        flush=True,
    )

    _plot_4panel(
        out_figure,
        shadow_win=wins["ridge_shadow"],
        flat_cal=flat_cal,
        shad_cal=shad_cal,
        sim_unc=sim_unc,
        sim_flat=sim_flat,
        sim_shad=sim_shad,
        real_flat_pdf=real_flat_pdf,
        real_flat_acf=roi_acfs["flat_sediment"],
        picmus_res=picmus_res,
    )

    overrides = flat_cal.overrides(seafloor_label="fkt231024_insas_seabed", max_density=5000.0)
    overrides["shadow_below_seabed_db"] = float(shad_cal.shadow_below_seabed_db)

    report = {
        "schema": "gpusonar.open_sas_calibration/1.0",
        "runtime": {
            "total_wall_s": float(time.perf_counter() - t_all),
            "peak_rss_mb": _peak_rss_mb(),
            "omp_num_threads": int(os.environ.get("OMP_NUM_THREADS", "1") or "1"),
        },
        "part1_fkt231024_insas": {
            "dataset": "Schmidt Ocean FKt231024 S0609 TempusFugit InSAS + 25 cm DEM (Zenodo 17393662, CC BY 4.0)",
            "b25cm_meta": insas_data["b25_meta"],
            "i3cm_meta": insas_data["i3_meta"],
            "rois": roi_summaries,
            "recommended_overrides": overrides,
            "sas_minsas120_comparison": {
                "roi_m": [12.0, 12.0],
                "pixel_m": [0.03, 0.03],
                "pings": 12,
                "uncalibrated_sim": {
                    "density_per_m2": 18.0,
                    "sim_s": sim_unc["sim_s"],
                    "bp_s": sim_unc["bp_s"],
                    "scintillation_index": float(sim_unc["cal"].scintillation_index),
                    "cell_area_cm2": float(sim_unc["acf"]["cell_area_m2"] * 1.0e4),
                    "acf_fwhm_y_cm": float(sim_unc["acf"]["fwhm_y_m"] * 100.0),
                    "acf_fwhm_x_cm": float(sim_unc["acf"]["fwhm_x_m"] * 100.0),
                    "shadow_below_seabed_db": float(sim_unc["cal"].shadow_below_seabed_db),
                    "amp_pdf_ks_vs_real_flat": ks_unc_flat,
                    "db_pdf_ks_vs_real_shadow": ks_unc_shad,
                },
                "calibrated_flat_sim": {
                    "density_per_m2": cal_density,
                    "sim_s": sim_flat["sim_s"],
                    "bp_s": sim_flat["bp_s"],
                    "noise_rms_added": sim_flat["noise_rms_added"],
                    "scintillation_index": float(sim_flat["cal"].scintillation_index),
                    "cell_area_cm2": float(sim_flat["acf"]["cell_area_m2"] * 1.0e4),
                    "acf_fwhm_y_cm": float(sim_flat["acf"]["fwhm_y_m"] * 100.0),
                    "acf_fwhm_x_cm": float(sim_flat["acf"]["fwhm_x_m"] * 100.0),
                    "shadow_below_seabed_db": float(sim_flat["cal"].shadow_below_seabed_db),
                    "amp_pdf_ks_vs_real_flat": ks_cal_flat,
                },
                "calibrated_shadow_sim": {
                    "density_per_m2": cal_density,
                    "sim_s": sim_shad["sim_s"],
                    "bp_s": sim_shad["bp_s"],
                    "noise_rms_added": sim_shad["noise_rms_added"],
                    "scintillation_index": float(sim_shad["cal"].scintillation_index),
                    "cell_area_cm2": float(sim_shad["acf"]["cell_area_m2"] * 1.0e4),
                    "acf_fwhm_y_cm": float(sim_shad["acf"]["fwhm_y_m"] * 100.0),
                    "acf_fwhm_x_cm": float(sim_shad["acf"]["fwhm_x_m"] * 100.0),
                    "shadow_below_seabed_db": float(sim_shad["cal"].shadow_below_seabed_db),
                    "db_pdf_ks_vs_real_shadow": ks_cal_shad,
                },
            },
        },
        "part2_picmus_experimental": picmus_res["summary"],
    }

    clean_report = _sanitise_for_yaml_json(report)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(clean_report, indent=2) + "\n", encoding="utf-8")
    write_yaml_11(clean_report, out_yaml)

    if cleanup and work_dir.exists():
        shutil.rmtree(work_dir)
        print(f"Cleaned up {work_dir}", flush=True)

    return clean_report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch-and-run", action="store_true", help="fetch any missing datasets into --work-dir and run calibration")
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/open_data_cal/w5_sas"), help="cache directory for raw TIFF/HDF5 datasets")
    ap.add_argument("--cleanup", action="store_true", help="delete --work-dir after calibration finishes")
    ap.add_argument("--picmus-angles", type=int, default=11, help="number of plane-wave angles to compound for PICMUS experimental images")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "docs/calibration/open_sas_insas_picmus.json")
    ap.add_argument("--out-yaml", type=Path, default=REPO_ROOT / "docs/calibration/open_sas_insas_picmus.yaml")
    ap.add_argument("--out-figure", type=Path, default=REPO_ROOT / "docs/figures/calibration/open_sas_insas_picmus.png")
    args = ap.parse_args(argv)

    run_calibration(
        work_dir=args.work_dir,
        out_json=args.out_json,
        out_yaml=args.out_yaml,
        out_figure=args.out_figure,
        fetch=bool(args.fetch_and_run),
        cleanup=bool(args.cleanup),
        picmus_angles=int(args.picmus_angles),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
