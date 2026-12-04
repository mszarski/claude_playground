"""Tests for clean-room ocean climatology (`WOA23`), `Argo` CTD casts, ordered SSP ladder,
live multi-ping AUV CTD cast blending (`sonar-mhu8`), `GEBCO` tangent-plane bathymetry,
Hamilton `200 m` + `CRUST1.0` basement provenance (`sonar-cbu9`), and `tools/fetch_environment.py`."""

from __future__ import annotations

import datetime as dt
import json
import math
import subprocess
import sys
import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from gpusonar import acoustics, config, environment, environment_feeds as feeds, raytrace
from gpusonar.sim import bathymetry, bottom

ROOT = Path(__file__).resolve().parents[2]


# --- Synthetic NetCDF4 / ASCII fixture builders in tmp_path ------------------------------------------


def _write_synthetic_woa23_nc(path: Path) -> Path:
    """Create a CF-compliant synthetic 4-D `(time, depth, lat, lon)` WOA23 + GLODAP pH NetCDF4/HDF5 file."""
    depths = np.array([0.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0], dtype=np.float32)
    lats = np.array([35.5, 36.5, 37.5], dtype=np.float32)
    lons = np.array([-123.5, -122.5, -121.5], dtype=np.float32)
    # Two months (winter=1, summer=7 at index 0 and 6 in a 12-month cube)
    t_base = np.array([15.5, 14.8, 12.6, 10.1, 8.2, 5.9, 3.9, 2.3, 1.6], dtype=np.float32)
    s_base = np.array([33.5, 33.6, 33.8, 34.0, 34.15, 34.3, 34.48, 34.6, 34.68], dtype=np.float32)
    tsd_base = np.array([0.80, 0.75, 0.65, 0.45, 0.30, 0.18, 0.10, 0.05, 0.03], dtype=np.float32)
    ph_base = np.array([8.08, 8.05, 7.98, 7.88, 7.78, 7.68, 7.62, 7.66, 7.72], dtype=np.float32)

    t_cube = np.full((12, depths.size, lats.size, lons.size), -9999.0, dtype=np.float32)
    s_cube = np.full_like(t_cube, -9999.0)
    tsd_cube = np.full_like(t_cube, -9999.0)
    ph_cube = np.full_like(t_cube, -9999.0)

    for m in range(12):
        seasonal = 2.0 * math.sin(2.0 * math.pi * (m - 3) / 12.0) * np.exp(-depths / 60.0)
        for i, la in enumerate(lats):
            for j, lo in enumerate(lons):
                # Make NE corner below 1000 m a coastal/shelf mask cell to test NaN-aware bilinear weights
                t_col = t_base + seasonal - 0.4 * (la - 36.5) + 0.2 * (lo + 122.5)
                s_col = s_base + 0.05 * (la - 36.5)
                t_cube[m, :, i, j] = t_col
                s_cube[m, :, i, j] = s_col
                tsd_cube[m, :, i, j] = tsd_base
                ph_cube[m, :, i, j] = ph_base
                if i == 2 and j == 2:
                    t_cube[m, depths > 500.0, i, j] = -9999.0
                    s_cube[m, depths > 500.0, i, j] = -9999.0

    with h5py.File(path, "w") as hf:
        hf.create_dataset("lat", data=lats)
        hf.create_dataset("lon", data=lons)
        hf.create_dataset("depth", data=depths)
        for name, arr in (("t_an", t_cube), ("s_an", s_cube), ("t_sd", tsd_cube), ("phtsinsitutp", ph_cube)):
            ds = hf.create_dataset(name, data=arr)
            ds.attrs["_FillValue"] = np.float32(-9999.0)
    return path


def _write_synthetic_argo_nc(path: Path, *, lat: float, lon: float, epoch_s: float) -> Path:
    """Create a synthetic Argo GDAC multi-profile NetCDF4/HDF5 file (`PRES`, `TEMP`, `PSAL`, `JULD`)."""
    juld = (dt.datetime.fromtimestamp(epoch_s, tz=dt.timezone.utc) - feeds.ARGO_EPOCH_UTC).total_seconds() / 86400.0
    pres = np.array([[5.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0, 99999.0]], dtype=np.float32)
    temp = np.array([[17.2, 16.4, 14.0, 10.8, 8.5, 6.1, 4.0, 2.35, 99999.0]], dtype=np.float32)
    psal = np.array([[33.6, 33.65, 33.78, 33.98, 34.12, 34.28, 34.46, 34.58, 99999.0]], dtype=np.float32)

    with h5py.File(path, "w") as hf:
        hf.create_dataset("LATITUDE", data=np.array([lat], dtype=np.float64))
        hf.create_dataset("LONGITUDE", data=np.array([lon], dtype=np.float64))
        hf.create_dataset("JULD", data=np.array([juld], dtype=np.float64))
        for name, arr in (("PRES", pres), ("TEMP", temp), ("PSAL", psal)):
            ds = hf.create_dataset(name, data=arr)
            ds.attrs["_FillValue"] = np.float32(99999.0)
    return path


def _write_synthetic_gebco_nc(path: Path, *, center_lat: float = 36.5, center_lon: float = -122.2) -> Path:
    """Create a synthetic GEBCO NetCDF4 grid spanning shelf, slope, and a coastal land corner."""
    lats = np.linspace(center_lat - 0.06, center_lat + 0.06, 13, dtype=np.float64)
    lons = np.linspace(center_lon - 0.06, center_lon + 0.06, 13, dtype=np.float64)
    llon, llat = np.meshgrid(lons, lats)
    # West (-122.26) is deep (~420 m), East (-122.14) shoals onto land (+35 m)
    elev = -200.0 + 3800.0 * (llon - center_lon) + 400.0 * (llat - center_lat)
    with h5py.File(path, "w") as hf:
        hf.create_dataset("lat", data=lats)
        hf.create_dataset("lon", data=lons)
        hf.create_dataset("elevation", data=elev.astype(np.float32))
    return path


# --- 1. Seawater equations, WOA23 NetCDF4 interpolation, sigma_c & GLODAP pH shift -------------------


def test_roquet_2015_teos10_75term_matches_official_gsw_check_vectors():
    """Roquet et al. (2015) 75-term polynomial (coefficients from the GSW documentation's Table K.1, via secondary)
    reproduces all six official `gsw_sound_speed(SA, CT, p)` check values (`teos-10.org/pubs/gsw/html/gsw_sound_speed.html`)
    to 1e-11 m/s: this checks our transcription (ours), not the polynomial against the full Gibbs function."""
    sa = np.array([34.7118, 34.8915, 35.0256, 34.8472, 34.7366, 34.7324])
    ct = np.array([28.7856, 28.4329, 22.8103, 10.2600, 6.8863, 4.4036])
    p = np.array([10.0, 50.0, 125.0, 250.0, 600.0, 1000.0])
    want = np.array(
        [
            1542.426412426373,
            1542.558891663385,
            1530.801535436184,
            1494.551099295314,
            1487.622786765276,
            1484.271672296205,
        ]
    )
    got = feeds.sound_speed_teos10_poly_sa_ct(sa, ct, p)
    np.testing.assert_allclose(got, want, rtol=0.0, atol=1.0e-11)


def test_woa23_netcdf_interpolation_teos10_agreement_sigma_and_glodap_ph(tmp_path):
    woa_nc = _write_synthetic_woa23_nc(tmp_path / "woa23_synthetic.nc")
    prof_mac = feeds.load_woa23_profile(woa_nc, lat=36.2, lon=-122.4, month=7, equation="mackenzie")
    prof_t10 = feeds.load_woa23_profile(woa_nc, lat=36.2, lon=-122.4, month=7, equation="teos10_poly")

    assert prof_mac["depths_m"] == [0.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0]
    assert prof_mac["depths_m"] == prof_t10["depths_m"]
    # The 75-term polynomial's provenance as read (D-315, D-323): coefficients from the GSW documentation, Roquet et al. (2015)
    # not opened: `via secondary`, never "(confirmed)" (written so until the audit of 2026-12-03).
    eq = prof_t10["provenance"]["sound_speed_equation"]
    assert "Roquet et al. (2015)" in eq and "via secondary" in eq and "confirmed" not in eq

    # Standard ocean column (0..2000 m): Mackenzie (1981) and TEOS-10 75-term agree within < 0.15 m/s
    c_mac = np.asarray(prof_mac["speeds_m_s"])
    c_t10 = np.asarray(prof_t10["speeds_m_s"])
    depths = np.asarray(prof_mac["depths_m"])
    assert np.max(np.abs(c_mac[depths <= 2000.0] - c_t10[depths <= 2000.0])) < 0.15
    assert np.max(np.abs(c_mac - c_t10)) < 0.25

    # sigma_m_s propagated from WOA23 t_sd via |dc/dT| * t_sd: surface t_sd=0.80 K -> ~2.5-3.5 m/s, deep 0.03 K -> ~0.14 m/s
    sig = np.asarray(prof_mac["sigma_m_s"])
    assert sig.shape == depths.shape
    assert 2.0 < sig[0] < 4.0 and 0.08 < sig[-1] < 0.20
    dc_dt_0 = abs(feeds.sound_speed_temperature_derivative(prof_mac["temperature_c"][0], prof_mac["salinity_psu"][0], 0.0))
    assert sig[0] == pytest.approx(dc_dt_0 * 0.80, rel=1.0e-3)

    # GLODAP / WOA site pH shifts low-frequency Francois-Garrison boric-acid absorption (~1 kHz relaxation)
    assert "pH_profile" in prof_mac and 7.6 < prof_mac["pH"] < 8.1
    alpha_low_ph = feeds.seawater_absorption_db_per_m(1500.0, temperature_c=4.0, salinity_psu=34.5, depth_m=1000.0, pH=7.62)
    alpha_std_ph = feeds.seawater_absorption_db_per_m(1500.0, temperature_c=4.0, salinity_psu=34.5, depth_m=1000.0, pH=8.00)
    # Lower pH reduces borate ion concentration -> significantly lower boric-acid absorption at 1.5 kHz
    assert alpha_low_ph < 0.65 * alpha_std_ph


# --- 2. Ordered SSP ladder (`cast -> forecast -> woa23`), staleness, Haversine & anchoring -----------


def test_resolve_ssp_ladder_fallback_reasons_and_local_anchoring(tmp_path):
    woa_nc = _write_synthetic_woa23_nc(tmp_path / "woa23.nc")
    t0 = 1.700000e+09

    fresh_near_cast = _write_synthetic_argo_nc(tmp_path / "argo_fresh.nc", lat=36.52, lon=-122.48, epoch_s=t0 - 2.0 * 86400.0)
    stale_cast = _write_synthetic_argo_nc(tmp_path / "argo_stale.nc", lat=36.52, lon=-122.48, epoch_s=t0 - 12.0 * 86400.0)
    distant_cast = _write_synthetic_argo_nc(tmp_path / "argo_far.nc", lat=38.50, lon=-122.48, epoch_s=t0 - 1.0 * 86400.0)

    forecast_fresh = tmp_path / "forecast_fresh.json"
    forecast_fresh.write_text(
        json.dumps(
            {
                "lat": 36.55,
                "lon": -122.45,
                "epoch_s": t0 - 0.5 * 86400.0,
                "depths_m": [0.0, 50.0, 200.0, 1000.0, 2000.0],
                "temperature_c": [16.0, 13.2, 8.8, 4.1, 2.3],
                "salinity_psu": [33.6, 33.8, 34.1, 34.45, 34.6],
            }
        ),
        encoding="utf-8",
    )
    forecast_stale = tmp_path / "forecast_stale.json"
    forecast_stale.write_text(
        json.dumps(
            {
                "lat": 36.55,
                "lon": -122.45,
                "epoch_s": t0 - 15.0 * 86400.0,
                "depths_m": [0.0, 100.0, 1000.0],
                "temperature_c": [16.0, 10.0, 4.0],
                "salinity_psu": [33.6, 34.0, 34.5],
            }
        ),
        encoding="utf-8",
    )

    # Case A: Fresh near Argo cast wins over forecast and WOA23
    res_a = feeds.resolve_ssp_ladder(
        36.5, -122.5, cast=fresh_near_cast, forecast=forecast_fresh, woa=woa_nc, ref_epoch_s=t0, max_days=7.0, max_distance_km=100.0
    )
    assert res_a["selected_rung"] == "cast"
    assert res_a["skipped"] == []
    assert res_a["profile"]["distance_km"] < 5.0 and res_a["profile"]["age_days"] == pytest.approx(2.0, abs=1.0e-3)

    # Case B: Stale cast (> 7 d) falls back to fresh forecast with explicit staleness provenance
    res_b = feeds.resolve_ssp_ladder(
        36.5, -122.5, cast=stale_cast, forecast=forecast_fresh, woa=woa_nc, ref_epoch_s=t0, max_days=7.0, max_distance_km=100.0
    )
    assert res_b["selected_rung"] == "forecast"
    assert len(res_b["skipped"]) == 1 and res_b["skipped"][0]["rung"] == "cast"
    assert any("stale" in r for r in res_b["skipped"][0]["reasons"])

    # Case C: Distant cast (> 100 km) AND stale forecast fall back to WOA23, plus local-CTD anchoring
    res_c = feeds.resolve_ssp_ladder(
        36.5,
        -122.5,
        cast=distant_cast,
        forecast=forecast_stale,
        woa=woa_nc,
        ref_epoch_s=t0,
        month=7,
        max_days=7.0,
        max_distance_km=100.0,
        anchor_local_c=1512.0,
        anchor_depth_m=50.0,
        anchor_decay_m=80.0,
    )
    assert res_c["selected_rung"] == "woa23" and res_c["anchored"] is True
    skipped_rungs = {s["rung"]: s["reasons"] for s in res_c["skipped"]}
    assert any("too_far" in r for r in skipped_rungs["cast"])
    assert any("stale" in r for r in skipped_rungs["forecast"])
    z_c = np.asarray(res_c["profile"]["depths_m"])
    c_c = np.asarray(res_c["profile"]["speeds_m_s"])
    assert float(np.interp(50.0, z_c, c_c)) == pytest.approx(1512.0, abs=1.0e-9)

    # Network URLs are refused unless allow_network=True is explicitly requested
    with pytest.raises(PermissionError, match="allow_network=True"):
        feeds.load_woa23_profile("https://example.invalid/woa23.nc", lat=36.5, lon=-122.5)


# --- 3. Live multi-ping AUV CTD cast blending (`blend_live_cast_into_profile`, `sonar-mhu8`) ---------


def test_blend_live_cast_into_profile_eliminates_false_duct_and_traces_rays():
    """`sonar-mhu8`: multi-ping AUV dive bins `[10..120 m]` blended into a `4000 m` `pre_mission`
    profile reproduce exact count-weighted CTD bins in `[10..120 m]`, stay continuous with bounded
    `|dc/dz|` across `120 m` (unlike unblended stitching), collapse `sigma_m_s` in `[10..120 m]`,
    and trace cleanly through `gpusonar.raytrace.Profile`."""
    z_ref = np.array([0.0, 20.0, 50.0, 100.0, 120.0, 121.0, 200.0, 500.0, 1000.0, 2000.0, 4000.0])
    c_ref = np.array([1510.0, 1508.5, 1503.0, 1495.0, 1492.0, 1491.9, 1488.0, 1483.0, 1481.0, 1492.0, 1524.0])
    sig_ref = np.array([1.8, 1.7, 1.5, 1.2, 1.1, 1.1, 0.9, 0.5, 0.3, 0.2, 0.15])

    # Warm upper-ocean eddy (+2.4 m/s at 120 m), including two ping batches at 120 m to verify count weighting
    z_bins = np.array([10.0, 30.0, 60.0, 90.0, 120.0, 120.0])
    c_bins = np.array([1512.2, 1509.4, 1504.1, 1498.5, 1494.2, 1494.6])
    counts = np.array([9.0, 16.0, 25.0, 16.0, 10.0, 30.0])
    expected_120 = (10.0 * 1494.2 + 30.0 * 1494.6) / 40.0  # 1494.5 m/s (+2.5 m/s above c_ref(120)=1492.0)

    blended = environment.blend_live_cast_into_profile(
        z_bins, c_bins, counts, z_ref, c_ref, sig_ref, decay_m=75.0, sample_sigma_m_s=0.08
    )
    zb = np.asarray(blended["depths_m"])
    cb = np.asarray(blended["speeds_m_s"])
    sb = np.asarray(blended["sigma_m_s"])

    # 1. Exact measured count-weighted speeds at every observed bin in [10..120 m]
    for z_chk, c_chk in ((10.0, 1512.2), (30.0, 1509.4), (60.0, 1504.1), (90.0, 1498.5), (120.0, expected_120)):
        assert float(np.interp(z_chk, zb, cb)) == pytest.approx(c_chk, abs=1.0e-12)

    # 2. Continuity & bounded gradient across the 120 m bottom of the AUV dive vs unblended stitch
    unblended_c = np.where(z_ref <= 120.0, np.interp(z_ref, [10.0, 30.0, 60.0, 90.0, 120.0], [1512.2, 1509.4, 1504.1, 1498.5, expected_120]), c_ref)
    unblended_grad_120 = abs((unblended_c[5] - unblended_c[4]) / (z_ref[5] - z_ref[4]))
    assert unblended_grad_120 > 2.0  # artificial -2.6 s^-1 false thermocline kink over 1 m!

    grad_blended = np.diff(cb) / np.diff(zb)
    near_120 = (zb[:-1] >= 115.0) & (zb[1:] <= 250.0)
    # Reference gradient there is -0.10 to -0.049 s^-1; exp(-dz/75) adds -2.5/75 = -0.033 s^-1 -> |dc/dz| < 0.16 s^-1!
    assert np.max(np.abs(grad_blended[near_120])) < 0.16
    assert abs(float(np.interp(120.01, zb, cb)) - float(np.interp(119.99, zb, cb))) < 5.0e-3

    # Deep water (4000 m, > 50 decay lengths below 120 m) is untouched
    assert cb[-1] == pytest.approx(c_ref[-1], abs=1.0e-9)

    # 3. Uncertainty collapses inside [10..120 m] and restores sigma_ref across decay_m below
    in_band = (zb >= 10.0) & (zb <= 120.0)
    assert np.max(sb[in_band]) <= 0.08 / math.sqrt(9.0) + 1.0e-9
    assert float(np.interp(120.0, zb, sb)) == pytest.approx(0.08 / math.sqrt(40.0), rel=1.0e-6)
    assert float(np.interp(120.0 + 75.0, zb, sb)) > 0.5 * float(np.interp(195.0, z_ref, sig_ref))
    assert sb[-1] == pytest.approx(sig_ref[-1], abs=1.0e-6)

    # 4. Traces cleanly through gpusonar.raytrace.Profile and raytrace.eigenrays
    prof = feeds.to_raytrace_profile(blended, water_depth_m=4000.0)
    assert isinstance(prof, raytrace.Profile)
    ray = raytrace.trace(prof, z0=60.0, launch=math.radians(3.0), r_end=5000.0)
    assert ray.ok and math.isfinite(ray.time) and 0.0 < ray.z < 4000.0
    ers = raytrace.eigenrays(prof, z_source=60.0, z_receiver=150.0, range_m=3000.0, max_bounces=1)
    assert len(ers) >= 1 and ers[0].time == pytest.approx(3000.0 / 1500.0, rel=0.03)


# --- 4. GEBCO NetCDF4 -> Bathymetry grid + Hamilton 200 m & CRUST1.0 basement provenance -------------


def test_gebco_bathymetry_projection_and_hamilton_crust1_lookup(tmp_path):
    gebco_nc = _write_synthetic_gebco_nc(tmp_path / "gebco_patch.nc", center_lat=36.5, center_lon=-122.2)
    bathy_dict = feeds.load_gebco_bathymetry(
        gebco_nc,
        lat_bounds=(36.45, 36.55),
        lon_bounds=(-122.25, -122.15),
        origin_lat=36.5,
        origin_lon=-122.2,
    )
    assert len(bathy_dict["x"]) >= 9 and len(bathy_dict["y"]) >= 9
    assert np.all(np.diff(bathy_dict["x"]) > 0.0) and np.all(np.diff(bathy_dict["y"]) > 0.0)
    assert 0.0 < bathy_dict["land_fraction"] < 0.5

    # Loads directly into both bathymetry.make_bathymetry and feeds.to_bathymetry_grid (BathymetryGrid)
    bed_a = bathymetry.make_bathymetry(bathy_dict)
    bed_b = feeds.to_bathymetry_grid(bathy_dict)
    assert isinstance(bed_a, feeds.BathymetryGrid) and isinstance(bed_b, bathymetry.Bathymetry)
    # At origin (0, 0), elevation is -200 m -> depth +200 m; west (y = -3000 m) is deeper, NE corner (5600, 4500) clips land (+10 m elev) at 0 m
    assert float(bed_a.depth(0.0, 0.0)) == pytest.approx(200.0, abs=1.0)
    assert float(bed_a.depth(0.0, -3000.0)) > 280.0
    assert float(bed_a.depth(0.0, 4500.0)) == pytest.approx(10.0, abs=1.0)
    assert float(bed_a.depth(5600.0, 4500.0)) == pytest.approx(0.0, abs=1.0e-9)
    gx, gy = bed_a.gradient(0.0, -1000.0)
    assert math.isfinite(float(gx)) and float(gy) < 0.0  # shoals eastward -> d(depth)/dy < 0

    # Hamilton (1980) / Hamilton & Bachman (1982) 200 m shelf break + CRUST1.0 basement rows
    shelf = feeds.lookup_seabed_and_crust(140.0, grain_size_phi=2.5)
    assert shelf["province"] == "continental_terrace"
    assert shelf["sediment_name"] == "fine_sand" and shelf["sediment_gradient_per_s"] == 20.0
    assert shelf["basement_name"] == "crust1_continental_basement"
    assert shelf["basement"]["vp_m_s"] == pytest.approx(6000.0)
    assert shelf["basement"]["vs_m_s"] == pytest.approx(3500.0)
    assert shelf["basement"]["density_g_cm3"] == pytest.approx(2.72)
    assert shelf["regressions"]["jr2007_insitu_speed_ratio"] == pytest.approx(1.190 - 0.03956 * 2.5 + 1.9476e-3 * 6.25)

    abyss = feeds.lookup_seabed_and_crust(3800.0)
    assert abyss["province"] == "abyssal_plain"
    assert abyss["sediment_name"] == "clay" and abyss["sediment_gradient_per_s"] == 1.0
    assert abyss["basement_name"] == "crust1_oceanic_basalt"
    assert abyss["basement"]["vp_m_s"] == pytest.approx(5000.0)
    assert abyss["basement"]["vs_m_s"] == pytest.approx(2500.0)
    assert abyss["basement"]["density_g_cm3"] == pytest.approx(2.55)

    # Custom CRUST1.0 8-layer + mantle ASCII tile (`getCN1point` format: vp_km_s vs_km_s rho_g_cm3 bottom_km)
    crust_ascii = tmp_path / "crust1_point.txt"
    crust_ascii.write_text(
        "# vp vs rho bnd_km\n"
        "1.50 0.00 1.02 -3.20\n"
        "3.81 1.94 2.30 -3.20\n"
        "1.85 0.45 1.92 -3.55\n"
        "2.50 1.05 2.15 -3.80\n"
        "0.00 0.00 0.00 -3.80\n"
        "5.10 2.60 2.58 -5.50\n"
        "6.60 3.70 2.85 -8.20\n"
        "7.10 4.05 3.05 -10.50\n"
        "8.10 4.55 3.32 -10.50\n",
        encoding="utf-8",
    )
    tiled = feeds.lookup_seabed_and_crust(3200.0, crust1_tile=crust_ascii)
    assert tiled["sediment_thickness_m"] == pytest.approx(600.0)
    assert tiled["basement"]["vp_m_s"] == pytest.approx(5100.0)
    assert tiled["basement"]["vs_m_s"] == pytest.approx(2600.0)
    assert tiled["basement"]["density_g_cm3"] == pytest.approx(2.58)

    # Verify new configs/sediments.yaml entries directly through gpusonar.sim.bottom
    for row_name, vp, vs, rho in (
        ("crust1_oceanic_basalt", 5000.0, 2500.0, 2.55),
        ("crust1_continental_basement", 6000.0, 3500.0, 2.72),
    ):
        assert bottom.is_reflection_only(row_name)
        with pytest.warns(UserWarning, match="delta"):
            hs = bottom.halfspace(row_name, 1500.0)
        assert hs["speed"] == pytest.approx(vp)
        assert hs["shear_speed"] == pytest.approx(vs)
        assert hs["density"] == pytest.approx(rho)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            par_el = bottom.sediment_reflection(row_name, shear=True)
            par_fl = bottom.sediment_reflection(row_name, shear=False)
        # Between shear critical angle (53.1 deg basalt, 64.6 deg basement) and compressional critical angle
        # (72.5 deg basalt, 75.5 deg basement), shear conversion produces strong bottom loss vs fluid total reflection
        g_conv = math.radians(68.0)
        bound = 0.70 if row_name == "crust1_oceanic_basalt" else 0.85
        assert abs(complex(bottom.reflection(g_conv, **par_el))) < bound
        assert abs(complex(bottom.reflection(g_conv, **par_fl))) > 0.995
        g_sub = math.radians(20.0)
        assert abs(complex(bottom.reflection(g_sub, **par_el))) > 0.985


# --- 5. `tools/fetch_environment.py` CLI & YAML `_Loader` / `safe_load` round-tripping ---------------


def test_fetch_environment_cli_and_yaml_safe_roundtrip(tmp_path):
    from test_yaml_numbers import numberish_strings

    woa_nc = _write_synthetic_woa23_nc(tmp_path / "woa.nc")
    gebco_nc = _write_synthetic_gebco_nc(tmp_path / "gebco.nc", center_lat=36.5, center_lon=-122.2)
    blend_csv = tmp_path / "live_bins.csv"
    blend_csv.write_text(
        "depth_m,speed_m_s,counts\n15.0,1511.2,12\n45.0,1506.4,20\n95.0,1497.1,15\n",
        encoding="utf-8",
    )

    out_prof = tmp_path / "profile.yaml"
    out_env = tmp_path / "site_env.yaml"
    out_bathy = tmp_path / "bathy.yaml"
    out_json = tmp_path / "bundle.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "fetch_environment.py"),
            "--woa",
            str(woa_nc),
            "--gebco",
            str(gebco_nc),
            "--blend-cast",
            str(blend_csv),
            "--lat",
            "36.5",
            "--lon",
            "-122.2",
            "--month",
            "7",
            "--equation",
            "teos10_poly",
            "--name",
            "monterey_canyon_test",
            "--out-profile",
            str(out_prof),
            "--out-env",
            str(out_env),
            "--out-bathy",
            str(out_bathy),
            "--json",
            str(out_json),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0

    for ypath in (out_prof, out_env, out_bathy):
        raw_text = ypath.read_text(encoding="utf-8")
        # Plain PyYAML safe_load must read ZERO numbers as strings (`test_yaml_numbers.py` discipline)
        plain_doc = yaml.safe_load(raw_text)
        assert list(numberish_strings(plain_doc)) == []
        # And round-trips identically through gpusonar.config._Loader
        loaded_doc = config.load_yaml(ypath)
        assert loaded_doc == plain_doc

    env_cfg = config.load_yaml(out_env)
    assert environment.problems([env_cfg]) == []
    resolved = environment.resolve(env_cfg, strict=True)
    assert resolved["name"] == "monterey_canyon_test"
    assert resolved["profile"] is not None and len(resolved["profile"]["depth"]) >= 10

    bathy_loaded = bathymetry.make_bathymetry(config.load_yaml(out_bathy))
    assert float(bathy_loaded.depth(0.0, 0.0)) == pytest.approx(200.0, abs=1.0)

    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["selected_rung"] == "cast_anchor_local"
    assert summary["ladder"]["selected_rung"] == "woa23"

    # Also verify --demo-synthetic runs completely offline and emits valid YAML
    demo_env = tmp_path / "demo_env.yaml"
    proc_demo = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "fetch_environment.py"), "--demo-synthetic", "--out-env", str(demo_env)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc_demo.returncode == 0
    demo_cfg = config.load_yaml(demo_env)
    assert list(numberish_strings(yaml.safe_load(demo_env.read_text(encoding="utf-8")))) == []
    assert environment.problems([demo_cfg]) == []


def test_esri_ascii_bathymetry_csv_cast_and_environment_hook(tmp_path):
    asc_path = tmp_path / "emodnet_patch.asc"
    asc_path.write_text(
        "ncols 4\n"
        "nrows 4\n"
        "xllcorner -122.04\n"
        "yllcorner 36.46\n"
        "cellsize 0.02\n"
        "NODATA_value -9999\n"
        "-180 -160 -130 -90\n"
        "-190 -170 -140 -100\n"
        "-200 -180 -150 -110\n"
        "-210 -190 -160 -120\n",
        encoding="utf-8",
    )
    bathy = environment.load_gebco_bathymetry(asc_path, lat_bounds=(36.46, 36.54), lon_bounds=(-122.04, -121.96))
    grid_obj = bathymetry.make_bathymetry(bathy)
    assert 130.0 < float(grid_obj.depth(0.0, 0.0)) < 190.0

    csv_cast = tmp_path / "vehicle_ctd.csv"
    csv_cast.write_text(
        "depth_m,temperature_c,salinity_psu,lat,lon,epoch_s\n"
        "0.0,15.2,33.7,36.50,-122.00,1700000000\n"
        "50.0,12.4,33.9,36.50,-122.00,1700000000\n"
        "180.0,9.1,34.1,36.50,-122.00,1700000000\n",
        encoding="utf-8",
    )
    cast = environment.load_ctd_cast(csv_cast, ref_lat=36.50, ref_lon=-122.00, ref_epoch_s=1.700050e+09)
    assert cast["accepted"] is True and cast["distance_km"] == pytest.approx(0.0, abs=1.0e-6)
    seabed = environment.lookup_seabed_and_crust(165.0)
    env_cfg = environment.from_feeds("shelf_csv_site", ssp_profile=cast, water_depth_m=165.0, seabed=seabed, bathymetry=bathy)
    assert environment.problems([env_cfg]) == []
    resolved = environment.resolve(env_cfg, strict=True)
    assert resolved["bottom"] == "fine_sand" and resolved["site_water_depth"] == 165.0

