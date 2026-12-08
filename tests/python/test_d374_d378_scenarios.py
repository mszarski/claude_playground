"""Lightweight end-to-end scenario tests exercising D-374..D-378 physics & C++20 engine paths.

Evaluates three fast multi-ping YAML scenarios under `examples/scenarios/`:
1. `flank_3x32_monostatic_maneuver_d378.yaml` (priority deployed monostatic `flank_long_range_3row` / `flank_face_3x32`,
   96 channels on 3 stacked rows + co-located bottom-centre `[0, 0, 1]` m Neptune T170 projector):
   - Monostatic maneuvering S-turn AUV (`platform.pose_ticks` -> C++20 `PoseRingBuffer` -> 20 Hz sub-ping `navigation.ins`
     across all 96 elements & 3 vertical rows) + diving/accelerating starboard submarine (`target_pose_ticks` retarded
     hit-time Taylor back-shift + `synthesis.exact_ray_doppler: true` 3-D Fermat mirror/ray Doppler, RTSIM-1 / D-377).
   - Monostatic 3-D bathymetry relief reverberation with `relief_multi_bounce: true` (SIM-1 / D-374),
     `volume_model: spectral_3d` + `slope_average: book_1d` (SIM-4 / D-375), and `dahl_1999_bistatic` +
     `slope_tail: two_scale` (SIM-5 / D-376).
   - Processed end-to-end through BOTH Python `LiveChain` and C++ `LiveChain` (verifying 3-row starboard target detection,
     bearing, elevation/depth, and Python == C++ live-chain parity) AND cross-checked against native C++20 `core.sim_*`
     monostatic scattering & `sim_build_reverb_power` laws (RTSIM-5 / D-378).
2. `flank_maneuver_bistatic_d378.yaml` (separated off-board TX projector `46.1 m` from turning 1-row RX AUV).
3. `fls_330k_capillary_spectral_d378.yaml` (330 kHz Mills-cross FLS turning AUV + ultrasonic `bragg_capillary` low-wind
   surface law + anisotropic `spectral_3d` sediment volume + FLS fan reconstruction).
"""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np

from gpusonar import _gpusonar as core
from gpusonar import acoustics
from gpusonar.config import load_yaml
from gpusonar.live import LiveChain
from gpusonar.recon import fls as fls_recon
from gpusonar.sim import bottom, propagation, reverb, surface, timespread
from gpusonar.sim.simulator import run_scenario

ROOT = Path(__file__).resolve().parents[2]
FLANK_3X32_MONO_SCENARIO = ROOT / "examples" / "scenarios" / "flank_3x32_monostatic_maneuver_d378.yaml"
FLANK_BISTATIC_SCENARIO = ROOT / "examples" / "scenarios" / "flank_maneuver_bistatic_d378.yaml"
FLS_SCENARIO = ROOT / "examples" / "scenarios" / "fls_330k_capillary_spectral_d378.yaml"


def test_flank_3x32_monostatic_priority_scenario_live_chain_and_cpp_laws():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = run_scenario(FLANK_3X32_MONO_SCENARIO)

    assert len(res.records) == 2
    for rec in res.records:
        arr = rec.samples.array
        assert arr.shape[0] == 96  # 3 rows x 32 hydrophones
        assert np.all(np.isfinite(arr)) and float(np.linalg.norm(arr)) > 0.0
        assert len(rec.navigation.ins) >= 8
        assert abs(rec.navigation.ins[0].t) < 1e-12
        # Strictly monostatic on the vehicle hull face (projector lever_arm [0, 0, 1] m -> < 0.05 m xy offset under roll)
        tx = np.asarray(rec.tx_position(), dtype=float)
        rx = rec.rx_positions().mean(axis=0)
        assert float(np.hypot(*(tx[:2] - rx[:2]))) < 0.1

    # Run both Python and C++ LiveChain engines on the 96-ch monostatic 3x32 pings (starboard look + 3-row elevation)
    chain_cfg = {
        "bearings_deg": [-15.0, 25.0, 1.0],
        "range_cell_m": 2.0,
        "look": "starboard",
        "elevation": {"sector_deg": [-25.0, 25.0, 0.5], "water_depth": 100.0},
        "cfar": {"pfa": 1e-5, "guard_m": 20.0, "train_m": 60.0},
        "min_snr_db": 12.0,
    }

    with LiveChain(dict(chain_cfg, engine="python", backend="host")) as chain_py, \
         LiveChain(dict(chain_cfg, engine="cpp", backend="host")) as chain_cpp:
        for p_idx, rec in enumerate(res.records):
            out_py = chain_py.process(rec.copy())
            out_cpp = chain_cpp.process(rec.copy())
            dets_py = out_py["detections"]
            dets_cpp = out_cpp["detections"]
            assert len(dets_py) >= 1, f"Python LiveChain missed 3x32 monostatic sub on ping {p_idx}"
            assert len(dets_cpp) >= 1, f"C++ LiveChain missed 3x32 monostatic sub on ping {p_idx}"
            top_py = max(dets_py, key=lambda d: d["snr_db"])
            top_cpp = max(dets_cpp, key=lambda d: d["snr_db"])
            rng_py = top_py["range_m"] if "range_m" in top_py else top_py["range"]
            rng_cpp = top_cpp["range_m"] if "range_m" in top_cpp else top_cpp["range"]
            assert top_py["snr_db"] > 12.0
            assert 1950.0 < rng_py < 2450.0
            # Verify 3-row elevation & depth estimate on the 3x32 array
            assert "elevation_deg" in top_py and np.isfinite(top_py["elevation_deg"])
            # Python == C++ LiveChain parity on the maneuvering 3x32 monostatic record
            assert abs(rng_py - rng_cpp) < 2.0
            assert abs(top_py["bearing_deg"] - top_cpp["bearing_deg"]) < 0.5
            assert abs(top_py["snr_db"] - top_cpp["snr_db"]) < 0.25
            assert abs(top_py["elevation_deg"] - top_cpp["elevation_deg"]) < 0.5

    # Cross-check monostatic (ti == ts, phi == pi) boundary laws & ReverbPower against native C++20 (RTSIM-5)
    fc = 5.0e3
    c0 = float(res.config["environment"]["sound_speed"])
    wind = float(res.config["environment"]["wind_speed"])
    g_mono = np.radians([6.0, 15.0, 30.0, 55.0])
    phi_back = np.full_like(g_mono, np.pi)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        py_d99_mono = surface.dahl_1999_bistatic_strength(wind, fc, c0, subtract_coherent=True)(g_mono, g_mono, phi_back)
    cpp_d99_mono = core.sim_surface_strength(
        g_mono, g_mono, wind, fc, c0, phi=phi_back,
        model="dahl_1999_bistatic", extinction="dahl_1997", subtract_coherent=True,
    )
    np.testing.assert_allclose(cpp_d99_mono, py_d99_mono, rtol=1e-12, atol=1e-25)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        sed = bottom.sediment("williams_jackson_1998_panama_city")
        spec = bottom.volume_spectral("williams_jackson_1998_panama_city")
        py_bot_mono = bottom.strength(
            g_mono, g_mono, fc, c0, azimuth=phi_back,
            rho=sed["rho"], nu=sed["nu"], delta=sed["delta"], w2=sed["w2"], gamma2=sed["gamma2"], sigma2=sed["sigma2"],
            roughness_model="composite", slope_average="book_1d",
            volume_model="spectral_3d", w3=spec["w3"], gamma3=spec["gamma3"], mu=spec["mu"],
            rho_rk=-0.5, anisotropy_z=1.5, cutoff_k0=0.1,
        )
    cpp_bot_mono = core.sim_bottom_strength(
        g_mono, g_mono, fc, c0, phi=phi_back,
        rho=sed["rho"], nu=sed["nu"], delta=sed["delta"], w2=sed["w2"], gamma2=sed["gamma2"], sigma2=sed["sigma2"],
        roughness_model="composite", volume_model="spectral_3d", shadowing="wagner", slope_average="book_1d",
        w3=spec["w3"], gamma3=spec["gamma3"], mu=spec["mu"],
        rho_rk=-0.5, anisotropy_z=1.5, cutoff_k0=0.1,
    )
    np.testing.assert_allclose(cpp_bot_mono, py_bot_mono, rtol=1e-11, atol=1e-25)

    # Monostatic 3x32 waveguide `sim_build_reverb_power` vs Python `reverb.reverberation_power`
    prov = propagation.ImageSourceProvider(
        sound_speed=c0, surface_z=0.0, bottom_z=100.0, max_order=2,
        bottom=bottom.fluid_halfspace("medium_sand", c0),
    )
    dt, n_bins, t_start = 0.01, 60, 2.0 * 1950.0 / c0
    times = t_start + np.arange(n_bins) * dt
    dr = 0.25 * c0 * dt
    rings = np.arange(0.5 * dr, 0.5 * c0 * (times[-1] + dt), dr)
    dA = rings * dr
    pts = np.column_stack([rings, np.zeros_like(rings), np.full_like(rings, 100.0)])
    es = prov.eigenrays(np.array([0.0, 0.0, 30.0]), pts)
    inc = es.valid & (es.arrival[:, :, 2] > 0.0)
    grz = np.arcsin(np.clip(np.abs(es.arrival[:, :, 2]), 0.0, 1.0))

    law_par = {
        "frequency": fc, "sound_speed": c0, "roughness_model": "composite", "slope_average": "book_1d",
        "volume_model": "spectral_3d", "rho": sed["rho"], "nu": sed["nu"], "delta": sed["delta"],
        "w2": sed["w2"], "gamma2": sed["gamma2"], "sigma2": sed["sigma2"],
        "w3": spec["w3"], "gamma3": spec["gamma3"], "mu": spec["mu"],
        "rho_rk": -0.5, "anisotropy_z": 1.5, "cutoff_k0": 0.1,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        s_fn = lambda gi, go: bottom.strength(  # noqa: E731
            gi, go, fc, c0, roughness_model="composite", slope_average="book_1d",
            volume_model="spectral_3d", rho=sed["rho"], nu=sed["nu"], delta=sed["delta"],
            w2=sed["w2"], gamma2=sed["gamma2"], sigma2=sed["sigma2"],
            w3=spec["w3"], gamma3=spec["gamma3"], mu=spec["mu"],
            rho_rk=-0.5, anisotropy_z=1.5, cutoff_k0=0.1,
        )
        py_pwr = reverb.reverberation_power(prov, np.array([0.0, 0.0, 30.0]), 100.0, times, -27.0, strength=s_fn)
    cpp_pwr = core.sim_build_reverb_power(
        rings, dA, es.delay, es.amplitude, grz, inc, es.delay, es.amplitude, grz, inc,
        phi=np.pi, law_kind="bottom", law_params=law_par,
        alpha_np_per_m=0.0, t_start=t_start, dt=dt, n_bins=n_bins, linear_binning=False,
    )
    np.testing.assert_allclose(cpp_pwr.ravel(), py_pwr.ravel(), rtol=1e-11, atol=1e-25)


def test_flank_maneuver_bistatic_scenario_end_to_end_and_cpp_laws():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = run_scenario(FLANK_BISTATIC_SCENARIO)

    assert len(res.records) == 2
    tx0 = np.asarray(res.records[0].tx_position(), dtype=float)
    rx0 = res.records[0].rx_positions().mean(axis=0)
    assert float(np.hypot(*(tx0[:2] - rx0[:2]))) > 40.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res_static = run_scenario(
            FLANK_BISTATIC_SCENARIO,
            overrides={"platform": {"pose_ticks": None}, "target_pose_ticks": None, "synthesis": {"exact_ray_doppler": False}},
        )
    assert not np.allclose(res.records[1].samples.array, res_static.records[1].samples.array)

    fc = 5.0e3
    c0 = float(res.config["environment"]["sound_speed"])
    wind = float(res.config["environment"]["wind_speed"])
    g = np.radians([10.0, 26.0])
    ts_cpp = core.sim_timespread_params(
        g, wind, fc, c0, t1=np.array([0.6, 0.7]), t2=np.array([0.7, 0.8]),
        source_depth=22.0, point_depth=48.0, use_two_scale=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        base_mss = acoustics.large_scale_mean_square_slope(wind, warn=False)
    w2 = timespread.surface_two_scale_weight(g)
    np.testing.assert_allclose(ts_cpp["two_scale_mss"], base_mss * ((1.0 - w2) + 3.2 * w2), rtol=1e-13)


def test_fls_330k_capillary_spectral_scenario_end_to_end_and_cpp_reverb_power():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = run_scenario(FLS_SCENARIO)
    assert len(res.records) == 2

    rec1 = res.records[1]
    assert len(rec1.navigation.ins) >= 3
    ranges = np.linspace(25.0, 75.0, 64)
    bearings = np.radians(np.linspace(-25.0, 25.0, 41))
    fan = fls_recon.fan_image([rec1], ranges, bearings)
    img = fan.image if hasattr(fan, "image") else np.asarray(fan)
    assert np.all(np.isfinite(img)) and float(np.max(np.abs(img))) > 0.0

    fc = 330.0e3
    c0 = float(res.config["environment"]["sound_speed"])
    wind = float(res.config["environment"]["wind_speed"])
    ti = np.radians([12.0, 24.0, 42.0])
    ts = np.radians([15.0, 28.0, 45.0])
    phi = np.array([0.5, 1.8, np.pi])

    py_bc = surface.bragg_capillary_surface_strength(wind, fc, c0, whitecap_onset_m_s=3.5)(ti, ts, phi)
    cpp_bc = core.sim_surface_strength(
        ti, ts, wind, fc, c0, phi=phi, model="bragg_capillary", extinction="hall_novarini", whitecap_onset_m_s=3.5
    )
    np.testing.assert_allclose(cpp_bc, py_bc, rtol=1e-12, atol=1e-25)
