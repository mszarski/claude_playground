"""Offline & real-result calibration tests for `tools/calibrate_open_sas.py`.

Validates:
1. CLI `--help` exits `0` with zero side effects in a clean working directory.
2. Synthetic co-registered `3 cm` SAS backscatter + `25 cm` bathymetry GeoTIFFs in `tmp_path`
   (including `float32` `3.4028e+38` nodata borders, dB backscatter conversion, window
   selection for flat / rough / ridge-shadow, `simcal.calibrate_sas_image`, 2-D ACF FWHM,
   and strict YAML-1.1 float formatting with zero `NUMBERISH` string exponents).
3. Committed derived calibration outputs (`docs/calibration/open_sas_insas_picmus.json`,
   `docs/calibration/open_sas_insas_picmus.yaml`, `docs/figures/calibration/open_sas_insas_picmus.png`)
   from real Schmidt Ocean `FKt231024` InSAS + `25 cm` DEM and experimental `128`-ch `PICMUS`.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter
import yaml

from gpusonar import simcal

ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = ROOT / "tools" / "calibrate_open_sas.py"
JSON_PATH = ROOT / "docs" / "calibration" / "open_sas_insas_picmus.json"
YAML_PATH = ROOT / "docs" / "calibration" / "open_sas_insas_picmus.yaml"
FIG_PATH = ROOT / "docs" / "figures" / "calibration" / "open_sas_insas_picmus.png"

NUMBERISH = re.compile(r"^[-+]?(?:\d[\d_]*\.?\d*|\.\d+)[eE][-+]?\d+$|^[-+]?(?:inf|infinity|nan)$", re.IGNORECASE)


def _load_tool():
    spec = importlib.util.spec_from_file_location("calibrate_open_sas", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _numberish_strings(value, where=""):
    if isinstance(value, dict):
        for k, v in value.items():
            if isinstance(k, str) and NUMBERISH.match(k.strip()):
                yield f"{where}.{k} (key)", k
            yield from _numberish_strings(v, f"{where}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _numberish_strings(v, f"{where}[{i}]")
    elif isinstance(value, str) and NUMBERISH.match(value.strip()):
        yield where, value


def test_cli_help_exits_zero_without_side_effects(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--help"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "usage:" in proc.stdout.lower()
    assert list(tmp_path.iterdir()) == []


def test_synthetic_3cm_sas_and_25cm_dem_geotiffs(tmp_path):
    mod = _load_tool()
    rng = np.random.default_rng(17)

    # Synthetic 25 cm DEM (96 x 96 px = 24 m x 24 m) and 3 cm InSAS (800 x 800 px = 24 m x 24 m)
    # with float32 nodata borders matching FKt231024 CARIS exports.
    nodata = np.float32(3.4028235e+38)
    x0, y_top = 619000.0, 85500.0

    dem = np.full((96, 96), -2600.0, dtype=np.float32)
    # Top-left quadrant (rows 8..48, cols 8..48): flat sediment (tiny 5 cm roughness)
    dem[8:48, 8:48] += rng.normal(0.0, 0.04, size=(40, 40)).astype(np.float32)
    # Top-right quadrant (rows 8..48, cols 48..88): rough volcanic outcrop (12 m relief)
    yy, xx = np.mgrid[0:40, 0:40]
    dem[8:48, 48:88] += (12.0 * np.exp(-((xx - 20.0) ** 2 + (yy - 20.0) ** 2) / 60.0)).astype(np.float32)
    # Bottom-left quadrant (rows 48..88, cols 8..48): sharp bathymetric ridge casting shadow
    dem[48:88, 8:48] += (4.5 * np.exp(-((yy - 16.0) ** 2) / 18.0)).astype(np.float32)
    # Bottom-right quadrant: mild slope
    dem[48:88, 48:88] += (0.05 * yy).astype(np.float32)
    # Nodata outer frame
    dem[:4, :] = nodata
    dem[-4:, :] = nodata
    dem[:, :4] = nodata
    dem[:, -4:] = nodata

    b25_path = tmp_path / "synth_b25cm.tiff"
    with rasterio.open(
        b25_path,
        "w",
        driver="GTiff",
        height=dem.shape[0],
        width=dem.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:32616",
        transform=from_origin(x0, y_top, 0.25, 0.25),
        nodata=float(nodata),
    ) as dst:
        dst.write(dem, 1)

    # Correlated complex Gaussian speckle on 3 cm grid -> Rayleigh/exponential intensity (SI ~ 1.0)
    h_s, w_s = 800, 800
    re = gaussian_filter(rng.standard_normal((h_s, w_s)), sigma=1.15)
    im = gaussian_filter(rng.standard_normal((h_s, w_s)), sigma=1.15)
    pwr = re**2 + im**2
    pwr /= float(np.mean(pwr))
    # Add acoustic shadow (-20 dB) behind ridge in bottom-left quadrant (rows 540..680, cols 60..390)
    pwr[540:680, 60:390] *= 0.01
    # Add bright ridge face (+8 dB) just in front of shadow
    pwr[460:530, 60:390] *= 6.3
    insas_db = (10.0 * np.log10(np.maximum(pwr, 1.0e-8))).astype(np.float32)
    insas_db[:34, :] = nodata
    insas_db[-34:, :] = nodata
    insas_db[:, :34] = nodata
    insas_db[:, -34:] = nodata

    i3_path = tmp_path / "synth_i3cm.tiff"
    with rasterio.open(
        i3_path,
        "w",
        driver="GTiff",
        height=h_s,
        width=w_s,
        count=1,
        dtype="float32",
        crs="EPSG:32616",
        transform=from_origin(x0, y_top, 0.03, 0.03),
        nodata=float(nodata),
    ) as dst:
        dst.write(insas_db, 1)

    extracted = mod.extract_insas_windows(b25_path, i3_path, dem_win_px=32, step_px=8, max_sas_win_px=256)
    wins = extracted["windows"]
    assert set(wins) == {"flat_sediment", "rough_volcanic", "ridge_shadow"}
    assert wins["flat_sediment"]["meta"]["std_z"] < 0.2
    assert wins["rough_volcanic"]["meta"]["relief_m"] > 8.0
    assert wins["ridge_shadow"]["meta"]["drop_db"] > 10.0

    cal_flat = simcal.calibrate_sas_image(wins["flat_sediment"]["power"], wins["flat_sediment"]["sas_res_m"], block=48)
    cal_shad = simcal.calibrate_sas_image(wins["ridge_shadow"]["power"], wins["ridge_shadow"]["sas_res_m"], block=48)
    assert 0.70 <= cal_flat.scintillation_index <= 1.45
    assert 15.0e-4 <= cal_flat.cell_area_m2 <= 120.0e-4
    assert cal_flat.density_per_m2 > 500.0
    assert cal_shad.shadow_below_seabed_db < -12.0

    acf_flat = mod.measure_acf_2d(wins["flat_sediment"]["power"], wins["flat_sediment"]["sas_res_m"], block=48)
    assert 0.04 <= acf_flat["fwhm_y_m"] <= 0.16
    assert 0.04 <= acf_flat["fwhm_x_m"] <= 0.16

    yaml_out = tmp_path / "cal_test.yaml"
    mod.write_yaml_11({"density": float(cal_flat.density_per_m2), "big": 3.8e4, "tiny": 1.5e-5, "bad": float("inf")}, yaml_out)
    doc = yaml.safe_load(yaml_out.read_text(encoding="utf-8"))
    assert list(_numberish_strings(doc)) == []
    assert isinstance(doc["big"], float) and doc["big"] == pytest.approx(38000.0)
    assert isinstance(doc["tiny"], float) and doc["tiny"] == pytest.approx(1.5e-5)
    assert doc["bad"] is None


def test_committed_real_insas_and_picmus_outputs():
    """Checks committed artefacts, not code: every bound reads the committed JSON/YAML/PNG of a past run of the
    calibration tool on downloaded data; no code under python/ or tools/ runs, so a code change cannot make it fail."""
    assert JSON_PATH.exists(), f"missing {JSON_PATH}"
    assert YAML_PATH.exists(), f"missing {YAML_PATH}"
    assert FIG_PATH.exists(), f"missing {FIG_PATH}"
    assert FIG_PATH.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # Strict YAML-1.1 number hygiene check
    yaml_doc = yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))
    bad_nums = list(_numberish_strings(yaml_doc))
    assert bad_nums == [], f"PyYAML parsed exponents as strings: {bad_nums}"

    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert data["runtime"]["peak_rss_mb"] < 600.0

    # Part 1: Schmidt Ocean FKt231024 InSAS + 25 cm DEM
    p1 = data["part1_fkt231024_insas"]
    rois = p1["rois"]
    assert set(rois) == {"flat_sediment", "rough_volcanic", "ridge_shadow"}
    for role, roi in rois.items():
        assert roi["window_coords"]["size_px"] == [512, 512], role

    flat_cal = rois["flat_sediment"]["sas_calibration"]
    rough_dem = rois["rough_volcanic"]["bathymetry_dem"]
    shad_cal = rois["ridge_shadow"]["sas_calibration"]
    assert 0.75 <= flat_cal["scintillation_index"] <= 1.30
    assert 20.0 <= flat_cal["cell_area_cm2"] <= 90.0
    assert flat_cal["density_per_m2"] > 1000.0
    assert rough_dem["relief_m"] > 25.0
    assert shad_cal["shadow_below_seabed_db"] < -18.0

    cmp_sas = p1["sas_minsas120_comparison"]
    unc = cmp_sas["uncalibrated_sim"]
    cal_f = cmp_sas["calibrated_flat_sim"]
    cal_s = cmp_sas["calibrated_shadow_sim"]
    assert cal_f["scintillation_index"] < 0.2 * unc["scintillation_index"]
    assert cal_f["amp_pdf_ks_vs_real_flat"] < 0.75 * unc["amp_pdf_ks_vs_real_flat"]
    assert cal_s["shadow_below_seabed_db"] < -18.0

    # Part 2: Experimental 128-ch PICMUS via BpKernel
    p2 = data["part2_picmus_experimental"]
    assert p2["n_channels"] == 128
    assert p2["sound_speed_m_s"] == pytest.approx(1540.0)
    assert p2["cyst_cnr_mean_db"] > 4.0
    sp = p2["speckle_calibration"]
    assert 0.8 <= sp["scintillation_index"] <= 1.6
    assert sp["shadow_below_seabed_db"] < -12.0
    wf = p2["wire_fwhm_6db_mm"]
    assert 0.25 <= wf["axial_mean"] <= 0.90
    assert 0.25 <= wf["lateral_mean"] <= 0.90
