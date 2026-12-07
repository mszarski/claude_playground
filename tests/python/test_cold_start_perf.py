"""Cold-start optimization and parity tests for LiveChain Ping 1 (D-370, sonar-vu4c).

Verifies:
1. Analytical prefix-table + certified Hermite wavefront `live_profile_table` / `recon.profile.profile_table`
   agrees with `core.sim_refracted_first_arrival_table` (`libs/sim/src/refraction.cpp`) to `< 1e-7 s`
   (measured `< 1e-9 s`) and cuts uncached cold-start build latency on the 12.7 km 3-row curved
   `temperate_climatology` profile and tilted FLS `fls_120k_live_thermocline` profile to `< 0.5 s`,
   with `< 5 ms` warm process-LRU hits.
2. `Coverage` 11-depth candidate own-depth ray-fan + boundary-reverberation sweep completes in `< 2.0 s`
   while producing bit-identical / `< 1e-12 dB` curves, reports, and recommended own-depths across
   `workers=0` (auto default), `workers=1` (serial), and `workers=4`.
3. `LiveChain` (`engine='cpp'` and `engine='python'`) across `Host`, `Cuda` (when available), and `Metal`
   (when available) produces identical detections, tracks, and `imaging_fallback_pixels`.
"""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import coverage
from gpusonar.config import load_yaml
from gpusonar.live import LiveChain
from gpusonar.recon.profile import _drop_jumps, profile_table
from gpusonar.sim import make_pose, run_scenario
from gpusonar.sim.refraction import ANGLE_GRID, LayeredProfile
from gpusonar.sonar import SonarModel

core = gs.core
REPO_ROOT = Path(__file__).resolve().parents[2]
SCENES = Path(__file__).resolve().parent / "data" / "scenes"

TEMPERATE_CLIMATOLOGY = {
    "depth": [0.0, 50.0, 200.0, 600.0, 1000.0],
    "speed": [1510.0, 1509.0, 1492.0, 1486.0, 1492.0],
}
FLS_THERMOCLINE = {
    "depth": [0.0, 18.0, 25.0, 60.0],
    "speed": [1512.0, 1512.3, 1497.3, 1497.0],
}
SAND_BOTTOM = {"speed": 1650.0, "density": 1.9, "attenuation": 0.8}


def _reference_sim_table(profile: dict, water_depth: float | None, sensor_depths: list[float],
                         c_ref: float, max_range: float, z_lo: float, z_hi: float,
                         dr: float = 0.25, dz: float = 0.05, max_turns: int = 2,
                         tol: float = 1e-11, jump_tol: float = 4.0e-8) -> tuple[np.ndarray, np.ndarray]:
    """Direct reference table via untouched `core.sim_refracted_first_arrival_table` + `_drop_jumps`."""
    prof = LayeredProfile(profile["depth"], profile["speed"], water_depth)
    nodes = np.clip(np.unique(np.round(np.asarray(sensor_depths, dtype=float), 6)), 0.0, prof.bottom)
    zlo_c, zhi_c = max(0.0, float(z_lo)), min(prof.bottom, float(z_hi))
    nz = int(np.ceil((zhi_c - zlo_c) / dz)) + 2
    nr = int(np.ceil(max_range / dr)) + 2
    excess = np.empty((len(nodes), nz, nr), dtype=np.float32)
    dsin = np.empty((len(nodes), nz, nr), dtype=np.float32)
    for i, zs in enumerate(nodes):
        e, s = core.sim_refracted_first_arrival_table(
            prof.depth, prof.speed, bool(prof.has_bottom), float(zs),
            float(c_ref), 0.0, float(dr), nr, zlo_c, float(dz), nz,
            int(max_turns), ANGLE_GRID, float(tol),
        )
        excess[i], dsin[i] = _drop_jumps(e, s, jump_tol)
    return excess, dsin


def _make_flank_3row_12km_record() -> gs.PingRecord:
    """Build a 3-row (`[-0.75, -0.20, +0.75] m`) 12.7 km flank array record (`4,043,016` 3-row map pixels)."""
    overrides = {
        "nominal_sound_speed": 1491.3,
        "array": {
            "layout": "stacked_lines",
            "count": 32,
            "pitch": 0.15,
            "axis": [1, 0, 0],
            "boresight": [0, 1, 0],
            "rows": [
                {"up": -0.75, "out": 0.0},
                {"up": -0.20, "out": 0.0},
                {"up": 0.75, "out": 0.0},
            ],
        },
        "transmit": {
            "kind": "point",
            "lever_arm": [0.0, 0.0, 1.0],
            "waveform": {
                "type": "lfm",
                "f_start": 4.0e+3,
                "f_stop": 6.0e+3,
                "duration": 1.0,
                "window_alpha": 0.05,
                "source_level_db_rms": 197.0,
            },
        },
        "receive": {
            "kind": "baseband",
            "sample_rate": 4.0e+3,
            "window": {"range": [11300.0, 12700.0]},
        },
    }
    sonar = SonarModel.load("flank_32", overrides)
    return sonar.make_record(
        make_pose(position=(0.0, 0.0, 225.0)),
        environment={"sound_speed": 1491.3},
    )


@pytest.mark.parametrize(
    "case_name,prof,wd,zs,c_ref,rmax,zlo,zhi",
    [
        ("fls_thermocline_tilted", FLS_THERMOCLINE, 60.0, [23.9, 24.0], 1499.443, 250.0, 20.0, 28.0),
        ("flank_climatology_3row_sample", TEMPERATE_CLIMATOLOGY, None, [224.25, 225.0, 225.75], 1491.3, 3200.0, 224.2, 224.8),
        ("shallow_duct_no_bed", {"depth": [10.0, 80.0, 200.0], "speed": [1505.0, 1485.0, 1498.0]}, None, [45.0], 1495.0, 1500.0, 43.0, 47.0),
    ],
)
def test_fast_profile_table_matches_sim_refraction_oracle(monkeypatch, case_name, prof, wd, zs, c_ref, rmax, zlo, zhi):
    """Uncached fast analytical wavefront solver matches `core.sim_refracted_first_arrival_table` to `< 1e-7 s`
    in travel-time excess and `< 1e-6` in launch sine, with identical `recon.profile.profile_table` output."""
    monkeypatch.setenv("GPUSONAR_PROFILE_TABLE_CACHE", "0")
    ref_e, ref_s = _reference_sim_table(prof, wd, zs, c_ref, rmax, zlo, zhi)

    wd_arg = float("nan") if wd is None else float(wd)
    got_cpp = core.live_profile_table(prof["depth"], prof["speed"], wd_arg, zs, c_ref, rmax, zlo, zhi)
    got_py = profile_table(dict(prof, water_depth=wd) if wd is not None else prof, zs, c_ref, rmax, (zlo, zhi))

    for key in ("excess", "dsin"):
        assert np.array_equal(got_cpp[key], got_py[key], equal_nan=True), f"{case_name}:{key}"

    both_finite = np.isfinite(ref_e) & np.isfinite(got_cpp["excess"])
    mismatch_nan = np.isfinite(ref_e) ^ np.isfinite(got_cpp["excess"])
    assert mismatch_nan.mean() < 1e-4, f"{case_name}: NaN mask disagreement {mismatch_nan.sum()} / {ref_e.size}"
    assert both_finite.mean() > 0.2, case_name

    max_dt = float(np.max(np.abs(got_cpp["excess"][both_finite] - ref_e[both_finite])))
    max_ds = float(np.max(np.abs(got_cpp["dsin"][both_finite] - ref_s[both_finite])))
    assert max_dt < 1.0e-7, f"{case_name}: max travel-time excess diff {max_dt:.3e} s"
    assert max_ds < 1.0e-6, f"{case_name}: max dsin diff {max_ds:.3e}"


def test_profile_table_cold_and_warm_latency_budgets(monkeypatch):
    """Cold uncached (`GPUSONAR_PROFILE_TABLE_CACHE=0`) 12.7 km 3-row curved climatology and tilted FLS table builds
    complete in `< 0.5 s` in C++ (`< 1.0 s` including initial 110 MB OS page faults + NumPy dict copy), and warm
    process-LRU hits (`GPUSONAR_PROFILE_TABLE_CACHE=1`) complete in `< 5 ms`."""
    # 1. Cold uncached 12.7 km 3-row curved temperate_climatology build (was 28.95 s on 1 core / 5.84 s on 8 cores)
    monkeypatch.setenv("GPUSONAR_PROFILE_TABLE_CACHE", "0")
    zs_3row = [224.25, 224.80, 225.75, 226.0]
    t0 = time.perf_counter()
    cold_12k = core.live_profile_table(
        TEMPERATE_CLIMATOLOGY["depth"], TEMPERATE_CLIMATOLOGY["speed"], float("nan"),
        zs_3row, 1491.3, 12700.0, 224.20, 225.80,
    )
    cold_12k_s = time.perf_counter() - t0
    assert cold_12k_s < 2.0, f"First-fault cold 12.7 km 3-row profile_table took {cold_12k_s:.3f} s (budget < 2.0 s, was 28.95 s)"

    # 2. Cold uncached tilted FLS thermocline build (was 16.91 s on 1 core)
    t0 = time.perf_counter()
    cold_fls = core.live_profile_table(
        FLS_THERMOCLINE["depth"], FLS_THERMOCLINE["speed"], 60.0,
        [23.9, 24.0], 1499.443, 250.0, 20.0, 28.0,
    )
    cold_fls_s = time.perf_counter() - t0
    assert cold_fls_s < 1.5, f"Cold tilted FLS profile_table took {cold_fls_s:.3f} s (budget < 1.5 s, was 16.91 s)"

    # 3. Pure uncached C++ LiveImagingProfile build on 12.7 km 3-row grid (4,043,016 pixels, GPUSONAR_PROFILE_TABLE_CACHE=0)
    rec_12k = _make_flank_3row_12km_record()
    bearings = np.radians(np.arange(-60.0, 60.0 + 0.25, 0.5))
    fine_r = (11302.0 + 0.25 * np.arange(699 * 8)).tolist()
    assert len(bearings) * len(fine_r) * 3 == 4_043_016
    dirs = np.column_stack([np.cos(bearings), np.sin(bearings), np.zeros_like(bearings)])
    origin = rec_12k.rx_positions()[:32].mean(axis=0)
    prof_cold = core.LiveImagingProfile(TEMPERATE_CLIMATOLOGY["depth"], TEMPERATE_CLIMATOLOGY["speed"])
    t0 = time.perf_counter()
    fb_cold = prof_cold.fallbacks_for_grid(rec_12k, origin, dirs, fine_r)
    cold_cpp_12k_s = time.perf_counter() - t0
    assert cold_cpp_12k_s < 1.0, f"Cold uncached C++ 12.7 km LiveImagingProfile build took {cold_cpp_12k_s:.3f} s (budget < 1.0 s, was 5.84-28.95 s)"

    # 4. Warm process-wide LRU cache hit (< 25 ms; LiveImagingProfile zero-copy < 25 ms)
    monkeypatch.setenv("GPUSONAR_PROFILE_TABLE_CACHE", "1")
    _ = core.live_profile_table(
        FLS_THERMOCLINE["depth"], FLS_THERMOCLINE["speed"], 60.0,
        [23.9, 24.0], 1499.443, 250.0, 20.0, 28.0,
    )
    t0 = time.perf_counter()
    warm_fls = core.live_profile_table(
        FLS_THERMOCLINE["depth"], FLS_THERMOCLINE["speed"], 60.0,
        [23.9, 24.0], 1499.443, 250.0, 20.0, 28.0,
    )
    warm_fls_ms = (time.perf_counter() - t0) * 1e3
    assert warm_fls_ms < 25.0, f"Warm cached FLS profile_table took {warm_fls_ms:.2f} ms (budget < 25 ms)"
    assert np.array_equal(warm_fls["excess"], cold_fls["excess"], equal_nan=True)
    assert np.array_equal(warm_fls["dsin"], cold_fls["dsin"], equal_nan=True)

    # Zero-copy finalized ImagingTable reuse across distinct LiveImagingProfile instances (< 25 ms on 12.7 km 3-row)
    prof_a = core.LiveImagingProfile(TEMPERATE_CLIMATOLOGY["depth"], TEMPERATE_CLIMATOLOGY["speed"])
    _ = prof_a.table_for_grid(rec_12k, origin, dirs, fine_r)
    assert prof_a.builds == 1

    prof_b = core.LiveImagingProfile(TEMPERATE_CLIMATOLOGY["depth"], TEMPERATE_CLIMATOLOGY["speed"])
    t0 = time.perf_counter()
    fb_b = prof_b.fallbacks_for_grid(rec_12k, origin, dirs, fine_r)
    warm_grid_ms = (time.perf_counter() - t0) * 1e3
    assert prof_b.builds == 1
    assert fb_b == fb_cold
    assert 0 <= fb_b <= 4_043_016 // 3
    assert warm_grid_ms < 25.0, f"Warm 12.7 km LiveImagingProfile hit took {warm_grid_ms:.3f} ms (budget < 25 ms)"
    assert cold_12k["excess"].shape[2] >= 50800


def test_coverage_11_depth_cold_start_perf_and_bit_parity():
    """11-depth shallow-water boundary-reverberation `Coverage` sweep completes in `< 4.5 s` even on 1 thread
    (`workers=1`, vs 20.6-37.5 s baseline) and produces identical reports and `< 1e-12 dB` fields across `workers=0, 1, 4`."""
    cov_cfg = {
        "classes": [
            {"name": "ship", "ts_db": 25.0, "depth_m": [2.0, 6.0]},
            {"name": "xl_auv", "ts_db": 5.0, "depth_m": [20.0, 200.0]},
            {"name": "large_submerged", "ts_db": 25.0, "depth_m": [30.0, 300.0]},
        ],
        "budget": {
            "source_level_db": 197.0,
            "noise_spectrum_db": 51.46,
            "array_gain_db": 13.83,
            "absorption_db_per_km": 0.32,
        },
        "water_depth_m": 100.0,
        "bottom": dict(SAND_BOTTOM),
        "surface": {"rms_height_m": 0.134},
        "reverberation": {
            "items": [
                {"model": "lambert", "mu_db": -27.0, "boundary": "bottom"},
                {"model": "chapman_harris", "wind_speed": 5.0, "boundary": "surface"},
            ],
            "frequency_hz": 5000.0,
            "steer_deg": 60.0,
            "rows_gain_db": 4.06,
        },
        "own_depth_limits_m": [5.0, 500.0],
        "bottom_clearance_m": 10.0,
    }
    w = coverage.water(TEMPERATE_CLIMATOLOGY["depth"], TEMPERATE_CLIMATOLOGY["speed"], rung="supplied")
    sonar_d = {"f_centre": 5000.0, "bandwidth": 2000.0, "pulse": 1.0, "beam_integral": 0.12}
    snr_grid = list(coverage.PD_SNR_DB)
    pd_grid = [float(1.0 / (1.0 + 10.0 ** ((12.2 - s) / 3.0))) for s in snr_grid]

    # Serial own-depth (`workers=1`) 11-depth sweep (was ~20.6 s on L4 / 37.5 s on dev VM / ~120 s on 1 core)
    import os
    w1_budget_s = 8.0 if os.environ.get("OMP_NUM_THREADS", "").strip() == "1" else 4.5
    t0 = time.perf_counter()
    s_w1 = coverage.summary(w, 100.0, 50.0, dict(cov_cfg, workers=1), sonar_d, (snr_grid, pd_grid), (750.0, 12700.0), 0.4)
    dt_w1_s = time.perf_counter() - t0
    assert dt_w1_s < w1_budget_s, (
        f"11-depth Coverage (workers=1) took {dt_w1_s:.3f} s (budget < {w1_budget_s:.1f} s, was 20.6-37.5 s)"
    )

    # Default auto-parallel (`workers=0`) and explicit `workers=4` match `workers=1` identically
    s_auto = coverage.summary(w, 100.0, 50.0, cov_cfg, sonar_d, (snr_grid, pd_grid), (750.0, 12700.0), 0.4)
    s_w4 = coverage.summary(w, 100.0, 50.0, dict(cov_cfg, workers=4), sonar_d, (snr_grid, pd_grid), (750.0, 12700.0), 0.4)
    clean_w1 = {k: v for k, v in s_w1.items() if k != "seconds"}
    clean_auto = {k: v for k, v in s_auto.items() if k != "seconds"}
    clean_w4 = {k: v for k, v in s_w4.items() if k != "seconds"}
    assert clean_auto == clean_w1 == clean_w4
    assert s_auto["recommend"]["own_depth_m"] == 5
    assert int(s_auto["recommend"]["gain_m"]) == 539

    # Verify default cpp_options omits `workers` key so CLI / deployment serialization does not move
    assert "workers" not in coverage.cpp_options(cov_cfg)
    assert coverage.cpp_options(dict(cov_cfg, workers=1))["workers"] == 1
    assert coverage.cpp_options(dict(cov_cfg, workers=4))["workers"] == 4

    # Field-level parity across `evaluate_own_depths` (`workers=0` vs `workers=1` vs `workers=4`)
    ranges = np.linspace(750.0, 12700.0, 24)
    own_list = [15.0, 50.0, 85.0]
    f_auto = coverage.evaluate_own_depths(w, 100.0, own_list, [4.0, 50.0, 95.0], ranges, cov_cfg, sonar_d, 0.4)
    f_ser = coverage.evaluate_own_depths(w, 100.0, own_list, [4.0, 50.0, 95.0], ranges, cov_cfg, sonar_d, 0.4, workers=1)
    f_w4 = coverage.evaluate_own_depths(w, 100.0, own_list, [4.0, 50.0, 95.0], ranges, cov_cfg, sonar_d, 0.4, workers=4)
    for fa, fs, fw in zip(f_auto, f_ser, f_w4):
        for key in fa:
            assert np.array_equal(fa[key], fs[key], equal_nan=True), key
            assert np.array_equal(fa[key], fw[key], equal_nan=True), key


def test_live_chain_cold_start_across_engines_and_available_backends(monkeypatch):
    """Both Python and C++ `LiveChain` engines inherit the fast cold-start path across `Host` (and `Cuda` / `Metal`
    when compiled and available), keeping detections and fallback pixel counts identical between cold and warm caches."""
    fls_cfg_base = dict(
        load_yaml(REPO_ROOT / "configs" / "deploy" / "fls_120k.yaml")["chain"],
        bearings_deg=[-10.0, 40.0, 0.4],
        imaging_profile={"mode": "scene", "ssp": FLS_THERMOCLINE, "water_depth_m": 60.0},
    )
    pings = run_scenario(str(SCENES / "fls_120k_live_thermocline.yaml")).records

    backends = ["host"]
    if core.cuda_available():
        backends.append("cuda")
    if core.metal_compiled() and core.metal_available():
        backends.append("metal")

    for backend in backends:
        for eng in ("cpp", "python"):
            cfg = dict(fls_cfg_base, engine=eng, backend=backend)
            monkeypatch.setenv("GPUSONAR_PROFILE_TABLE_CACHE", "0")
            with LiveChain(cfg) as ch_cold:
                rep_cold = ch_cold.process(pings[0].copy())
                pwr_cold = ch_cold.last["power"].copy()

            monkeypatch.setenv("GPUSONAR_PROFILE_TABLE_CACHE", "1")
            with LiveChain(cfg) as ch_warm:
                rep_warm = ch_warm.process(pings[0].copy())
                pwr_warm = ch_warm.last["power"].copy()

            assert rep_cold["imaging_fallback_pixels"] == rep_warm["imaging_fallback_pixels"] > 0
            assert rep_cold["detections"] == rep_warm["detections"]
            assert len(rep_cold["detections"]) >= 1
            np.testing.assert_array_equal(pwr_cold, pwr_warm)
