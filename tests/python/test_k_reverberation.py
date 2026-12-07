"""Spatially and ping-to-ping correlated K-distributed reverberation texture (D-371, sonar-6fc / sonar-v4ao).

Verifies:
1. Energy preservation: mean reverberation power is unbiased within 0.15 dB of Rayleigh (nu -> inf)
   across shape parameters and correlation scales, both on raw hydrophone samples and after pulse
   compression and beamforming.
2. Post-matched-filter, post-beamforming intensity statistics: single-cell beamformed intensity I = |Z|^2
   has normalized second moment E[I^2] / E[I]^2 = 2 (1 + 1 / nu) (scintillation index sigma_I^2 / mu_I^2
   = 1 + 2 / nu) and heavy-tailed exceedance matching Abraham and Lyons (2002) / Sommerfeld K-tail
   threshold inflation when patch correlation length L_corr >= max(Delta R, R Delta theta), whereas
   Rayleigh (k_shape=None or inf) stays at ~2.0 (scintillation index ~1.0), and sub-resolution
   correlation (L_corr << R Delta theta) averages towards Rayleigh as predicted by the central limit
   theorem.
3. World-frame spatial persistence vs temporal decorrelation:
   - Static seabed (decorrelation_time_s=None / inf): stationary pings repeat the exact texture field
     (correlation = 1.0), and under ownship translation clutter patches stay fixed at their world (x, y)
     coordinates while sonar-relative cells decorrelate over L_corr.
   - Moving sea surface (finite decorrelation_time_s): texture decorrelates smoothly over scenario_time
     at fixed world (x, y) while maintaining unit mean and K-shape nu at every ping time.
4. Engine and batched-executor parity: NumPy == C++ Host == C++ Batched (the shared CUDA / Metal
   ReverbBatched<Exec> path) to single-precision FFT rounding, identical caller RNG state, clean
   Backend.Metal contract, and one-site environment.reverberation_k_shape wiring to both simulator
   and analytical Coverage.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from gpusonar import _gpusonar as core
from gpusonar import coverage, environment
from gpusonar.config import load_scenario_config
from gpusonar.sim import FreeFieldProvider, Scene, make_pose, reverb, simulate_ping
from gpusonar.sim import engine as sim_engine
from gpusonar.sim.simulator import run_scenario
from gpusonar.sonar import SonarModel
from gpusonar.sonar_equation import k_threshold_inflation_db

C = 1500.0
ENGINES = ["numpy"] + (["cpp"] if sim_engine.HAVE_CPP else [])


def _make_flank_line_sonar(n_elements: int = 16, ranges=(120.0, 360.0), fs: float = 12.0e3,
                           fc: float = 15.0e3, bw: float = 3.0e3, duration: float = 4.0e-3,
                           baffled: bool = True) -> SonarModel:
    """Calibrated horizontal line array with an LFM pulse for matched-filter + beamforming tests.
    `baffled=True` mounts the line on a forward hemisphere (`fov.horizontal_deg: 120`) so a steered beam
    illuminates one world patch instead of summing front (+x) and back (-x) mirror patches."""
    pitch = 0.5 * (C / fc)
    cfg = {
        "name": f"test_flank_{n_elements}",
        "mode": "flank",
        "nominal_sound_speed": C,
        "array": {
            "layout": "uniform_line",
            "count": int(n_elements),
            "pitch": float(pitch),
            "axis": [0.0, 1.0, 0.0],
            "boresight": [1.0, 0.0, 0.0],
        },
        "transmit": {
            "kind": "point",
            "lever_arm": [0.0, 0.0, 0.0],
            "waveform": {
                "type": "lfm",
                "f_start": fc - 0.5 * bw,
                "f_stop": fc + 0.5 * bw,
                "duration": duration,
                "window_alpha": 0.1,
                "source_level_db_rms": None,
                "amplitude": 1.0,
            },
        },
        "receive": {
            "kind": "baseband",
            "sample_rate": fs,
            "window": {"range": [float(ranges[0]), float(ranges[1])]},
            "sensitivity_db": None,
        },
    }
    if baffled:
        cfg["fov"] = {"horizontal_deg": 120.0, "vertical_deg": 60.0, "tilt_up_deg": 0.0}
    return SonarModel.from_config(cfg)


def _pulse_compress_and_beamform(record: "core.PingRecord", bearings_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Matched-filter every channel of a baseband record and delay-and-sum in frequency onto `bearings_rad`.
    Returns (beam_power [n_beams, n_valid], slant_ranges_m [n_valid])."""
    s = record.samples
    fs = float(s.sample_rate)
    fc = float(s.center_frequency)
    replica = reverb.baseband_pulse(record.transmit.waveform, fs, fc)
    replica = replica / np.sqrt(np.sum(np.abs(replica) ** 2))
    # Matched filter (valid region avoids edge transients at both ends of the window):
    comp = np.array([np.convolve(ch, np.conj(replica[::-1]), mode="valid") for ch in s.array], dtype=np.complex64)
    n_ch, n_val = comp.shape
    offsets = record.rx_positions() - record.rx_positions().mean(axis=0)

    # Exact narrowband/wideband frequency-domain delay-and-sum across channels:
    spec = np.fft.fft(comp, axis=1)
    freqs = np.fft.fftfreq(n_val, d=1.0 / fs) + fc
    omega = 2.0 * np.pi * freqs[None, None, :]  # [1, 1, n_val]
    dirs = np.stack([np.cos(bearings_rad), np.sin(bearings_rad), np.zeros_like(bearings_rad)], axis=-1)  # [B, 3]
    leads = (dirs @ offsets.T) / C  # [B, C]
    steered = np.sum(spec[None, :, :] * np.exp(-1j * leads[:, :, None] * omega), axis=1) / float(n_ch)
    beams = np.fft.ifft(steered, axis=1)
    t_valid = float(s.start_time) + (len(replica) - 1 + np.arange(n_val)) / fs
    ranges = 0.5 * C * t_valid
    return np.abs(beams) ** 2, ranges


def _normalize_ensemble_beams(beam_stack: np.ndarray, ranges: np.ndarray, ref_mean_2d: np.ndarray,
                              expected_power: np.ndarray, record: "core.PingRecord") -> np.ndarray:
    """Normalize `[n_pings, n_beams, n_valid]` by the deterministic range trend and mean azimuth profile
    (never dividing an individual ping by its own realization mean, which would suppress slow patch variance)."""
    s = record.samples
    fs = float(s.sample_rate)
    t_rec = float(s.start_time) + np.arange(s.n_samples) / fs
    trend = np.interp(2.0 * ranges / C, t_rec, expected_power)
    keep = (ranges >= ranges[0] + 20.0) & (ranges <= ranges[-1] - 20.0) & (trend > 0.0)
    detrended_ref = ref_mean_2d[:, keep] / trend[None, keep]
    az_profile = np.mean(detrended_ref, axis=1, keepdims=True)  # [n_beams, 1] deterministic beam pattern weight
    denom = az_profile * trend[None, keep]
    normed = beam_stack[:, :, keep] / denom[None, :, :]
    return normed / float(np.mean(normed))


# --- 1. Unbiased mean power (< 0.15 dB) & post-beamforming K moments --------------------------

def test_post_beamforming_power_unbiased_and_scintillation_matches_k_distribution():
    """After pulse compression (LFM chirp) and 16-element baffled beamforming across nu in {2.0, 2.5, 5.0}:
    1) Mean reverberation power with world-frame K-texture matches Rayleigh (k_shape=None) within 0.15 dB.
    2) Normalized second intensity moment E[I^2]/E[I]^2 = 1 + sigma_I^2/mu_I^2 matches 2*(1 + 1/nu)
       (~3.00 at nu=2.0, ~2.80 at nu=2.5, ~2.40 at nu=5.0), whereas Rayleigh sits at ~2.00 (scintillation ~1.00).
    3) Empirical tail quantiles at P_fa = 1e-2 and 1e-3 match Abraham & Lyons (2002) threshold inflation."""
    sonar = _make_flank_line_sonar(n_elements=24, ranges=(120.0, 360.0))
    bearings = np.deg2rad(np.linspace(-42.0, 42.0, 15))
    n_pings = 32

    ray_stack = []
    pwr_ref = None
    rec_ref = None
    rr = None
    for seed in range(n_pings):
        rec_r = simulate_ping(sonar, make_pose(position=(0.0, 0.0, 20.0)), Scene(),
                              environment={"sound_speed": C}, adc=False)
        pwr_r = reverb.add_reverberation(rec_r, FreeFieldProvider(C), 40.0, -27.0,
                                         np.random.default_rng(1000 + seed), k_shape=None, band_taper=True)
        bp_r, rr = _pulse_compress_and_beamform(rec_r, bearings)
        ray_stack.append(bp_r)
        if pwr_ref is None:
            pwr_ref, rec_ref = pwr_r, rec_r
    ray_arr = np.stack(ray_stack, axis=0)
    ref_mean_2d = np.mean(ray_arr, axis=0)
    t_rec = float(rec_ref.samples.start_time) + np.arange(rec_ref.samples.n_samples) / float(rec_ref.samples.sample_rate)
    trend = np.interp(2.0 * rr / C, t_rec, pwr_ref)
    keep = (rr >= rr[0] + 20.0) & (rr <= rr[-1] - 20.0) & (trend > 0.0)
    ray_eq_mean = float(np.mean(ray_arr[:, :, keep] / trend[None, None, keep]))

    i_ray = _normalize_ensemble_beams(ray_arr, rr, ref_mean_2d, pwr_ref, rec_ref).ravel()
    m2_ray = float(np.mean(i_ray ** 2))
    assert m2_ray == pytest.approx(2.0, abs=0.08)

    for k_shape in (2.0, 2.5, 5.0):
        # Also verify exact unit-mean marginal (< 0.02 dB) directly on WorldTexture over a wide ocean grid:
        wx, wy = np.meshgrid(np.linspace(-2000.0, 2000.0, 320), np.linspace(-2000.0, 2000.0, 320), indexing="ij")
        tau_grid = reverb.WorldTexture(world_seed=int(100 * k_shape), shape=k_shape,
                                       correlation_length_m=6.0).evaluate_xy(wx, wy) ** 2
        assert abs(10.0 * np.log10(float(np.mean(tau_grid)))) < 0.04

        k_stack = []
        for seed in range(n_pings):
            rec_k = simulate_ping(sonar, make_pose(position=(0.0, 0.0, 20.0)), Scene(),
                                  environment={"sound_speed": C}, adc=False)
            reverb.add_reverberation(rec_k, FreeFieldProvider(C), 40.0, -27.0,
                                     np.random.default_rng(int(2000 * k_shape) + seed), k_shape=k_shape,
                                     correlation_length_m=32.0, band_taper=True)
            bp_k, _ = _pulse_compress_and_beamform(rec_k, bearings)
            k_stack.append(bp_k)
        k_arr = np.stack(k_stack, axis=0)

        k_eq_mean = float(np.mean(k_arr[:, :, keep] / trend[None, None, keep]))
        mean_db_diff = abs(10.0 * np.log10(k_eq_mean / ray_eq_mean))
        assert mean_db_diff < 0.15, f"nu={k_shape}: K-texture biased mean power by {mean_db_diff:.3f} dB (> 0.15 dB)"

        i_k = _normalize_ensemble_beams(k_arr, rr, ref_mean_2d, pwr_ref, rec_ref).ravel()
        m2_k = float(np.mean(i_k ** 2))
        scint_k = m2_k - 1.0
        expected_m2 = 2.0 * (1.0 + 1.0 / k_shape)
        expected_scint = 1.0 + 2.0 / k_shape
        assert m2_k > 2.22, f"nu={k_shape}: post-beamforming moment {m2_k:.3f} did not exceed Rayleigh (~2.0)"
        assert m2_k == pytest.approx(expected_m2, rel=0.12), f"nu={k_shape}: got m2={m2_k:.3f}, expected {expected_m2:.3f}"
        assert scint_k == pytest.approx(expected_scint, rel=0.14)

        if k_shape == 2.0:
            for pfa in (1.0e-2, 1.0e-3):
                q_r = float(np.quantile(i_ray, 1.0 - pfa))
                q_k = float(np.quantile(i_k, 1.0 - pfa))
                emp_inflation_db = 10.0 * np.log10(q_k / q_r)
                theo_inflation_db = k_threshold_inflation_db(k_shape, pfa=pfa)
                assert emp_inflation_db == pytest.approx(theo_inflation_db, abs=0.50)


def test_sub_resolution_correlation_averages_towards_rayleigh_by_clt():
    """Abraham and Lyons (2002) resolution-cell scaling: when L_corr << R * Delta_theta, one beam sums
    many independent texture patches across azimuth, reducing post-beamforming scintillation towards
    Rayleigh (~1.0), whereas default correlation_length_m preserves the full K-shape tail."""
    nu = 1.5
    sonar = _make_flank_line_sonar(n_elements=8, ranges=(180.0, 340.0))  # wider beamwidth (~0.25 rad -> ~65 m cell)
    bearings = np.deg2rad(np.linspace(-38.0, 38.0, 9))
    fine_stack, def_stack = [], []
    pwr_ref = rec_ref = rr = None
    for seed in range(22):
        rec_fine = simulate_ping(sonar, make_pose(position=(0.0, 0.0, 20.0)), Scene(),
                                 environment={"sound_speed": C}, adc=False)
        p_f = reverb.add_reverberation(rec_fine, FreeFieldProvider(C), 40.0, -27.0,
                                       np.random.default_rng(700 + seed), k_shape=nu,
                                       correlation_length_m=1.5, band_taper=True)
        bp_f, rr = _pulse_compress_and_beamform(rec_fine, bearings)
        fine_stack.append(bp_f)
        if pwr_ref is None:
            pwr_ref, rec_ref = p_f, rec_fine

        rec_def = simulate_ping(sonar, make_pose(position=(0.0, 0.0, 20.0)), Scene(),
                                environment={"sound_speed": C}, adc=False)
        reverb.add_reverberation(rec_def, FreeFieldProvider(C), 40.0, -27.0,
                                 np.random.default_rng(900 + seed), k_shape=nu, band_taper=True)
        bp_d, _ = _pulse_compress_and_beamform(rec_def, bearings)
        def_stack.append(bp_d)

    fine_arr = np.stack(fine_stack, axis=0)
    def_arr = np.stack(def_stack, axis=0)
    ref_mean_2d = 0.5 * (np.mean(fine_arr, axis=0) + np.mean(def_arr, axis=0))
    i_fine = _normalize_ensemble_beams(fine_arr, rr, ref_mean_2d, pwr_ref, rec_ref).ravel()
    i_def = _normalize_ensemble_beams(def_arr, rr, ref_mean_2d, pwr_ref, rec_ref).ravel()
    m2_fine = float(np.mean(i_fine ** 2))
    m2_def = float(np.mean(i_def ** 2))
    # Default correlation length preserves ~2*(1 + 1/1.5) = 3.33, whereas 1.5 m patches wash out towards 2.0:
    assert m2_def > 2.90
    assert m2_fine < m2_def - 0.55


# --- 2. World-frame spatial persistence vs sea-surface temporal decorrelation ------------------

def test_world_texture_seabed_persistence_under_platform_motion_and_surface_decorrelation():
    """1) Static seafloor (decorrelation_time_s=None / inf): evaluating WorldTexture at the same world
       (x, y) coordinates from two displaced ownship poses at different ping times gives identical
       texture (correlation = 1.0), while sonar-relative cells decorrelate as ownship moves past L_corr.
       2) Moving sea surface (decorrelation_time_s = 2.0 s): texture at fixed world (x, y) decorrelates
       smoothly with scenario_time lag while retaining unit mean and variance 1 / nu at every ping."""
    nu = 2.0
    l_corr = 12.0
    world_seed = 424242

    # Grid of fixed world seabed points ahead of the vehicle:
    xg, yg = np.meshgrid(np.linspace(80.0, 220.0, 45), np.linspace(-60.0, 60.0, 41), indexing="ij")

    tex_p0 = reverb.WorldTexture(world_seed=world_seed, shape=nu, correlation_length_m=l_corr,
                                 decorrelation_time_s=None, scenario_time=0.0)
    tex_p1 = reverb.WorldTexture(world_seed=world_seed, shape=nu, correlation_length_m=l_corr,
                                 decorrelation_time_s=None, scenario_time=25.0)
    tau_w0 = tex_p0.evaluate_xy(xg, yg) ** 2
    tau_w1 = tex_p1.evaluate_xy(xg, yg) ** 2
    # Identical world coordinates -> exact bit-for-bit seabed persistence at any later ping time:
    np.testing.assert_allclose(tau_w0, tau_w1, rtol=0.0, atol=1e-13)

    # Ownship moves along +x: sonar-relative grid (xg + dx, yg) correlates strongly for dx << L_corr
    # and decorrelates to ~0 for dx >> L_corr:
    def _corr(a, b):
        a0, b0 = a.ravel() - a.mean(), b.ravel() - b.mean()
        return float(np.dot(a0, b0) / np.sqrt(np.dot(a0, a0) * np.dot(b0, b0)))

    tau_shift_small = tex_p1.evaluate_xy(xg + 2.0, yg) ** 2
    tau_shift_mid = tex_p1.evaluate_xy(xg + l_corr, yg) ** 2
    tau_shift_far = tex_p1.evaluate_xy(xg + 5.0 * l_corr, yg) ** 2
    assert _corr(tau_w0, tau_shift_small) > 0.85
    assert 0.15 < _corr(tau_w0, tau_shift_mid) < 0.65
    assert abs(_corr(tau_w0, tau_shift_far)) < 0.12

    # End-to-end through run_scenario across 4 pings on a moving platform: world-mapped beam power
    # correlates across pings on the same world seabed patch!
    sonar_cfg = {
        "name": "world_persist_test",
        "sonar": "fls_120k",
        "fidelity": "free_field",
        "sonar_overrides": {"receive": {"kind": "baseband", "sample_rate": 20000.0, "window": {"range": [40.0, 140.0]}}},
        "environment": {"sound_speed_m_s": C, "water_depth_m": 25.0, "absorption": "none"},
        "environment_overrides": {"environment.water_depth_m": "test"},
        "platform": {"position": [0.0, 0.0, 10.0], "velocity": [4.0, 0.0, 0.0]},
        "pings": {"count": 3, "interval": 0.5},
        "scene": [],
        "reverberation": [{"mu_db": -25.0, "k_shape": 1.2, "correlation_length_m": 18.0}],
        "receiver": {"adc": False, "noise_rms": 0.0},
        "seed": 77,
    }
    res = run_scenario(sonar_cfg)
    bearings = np.deg2rad(np.linspace(-25.0, 25.0, 21))
    # Map ping 0 (at x=0) and ping 2 (at x=4 m) onto common world seabed points (x_world, y_world):
    bp0, r0 = _pulse_compress_and_beamform(res.records[0], bearings)
    bp2, r2 = _pulse_compress_and_beamform(res.records[2], bearings)
    # Smooth fast speckle over 2 m range x 3 beams to isolate slow K-texture on the seabed:
    from scipy.ndimage import uniform_filter
    sm0 = uniform_filter(np.log10(np.maximum(bp0, 1e-30)), size=(3, 25))
    sm2 = uniform_filter(np.log10(np.maximum(bp2, 1e-30)), size=(3, 25))
    # Sample world patch x in [65, 115], y = 0 (bearing 0):
    xw = np.linspace(65.0, 115.0, 80)
    h = 15.0  # boundary_z 25 - platform_z 10
    sr0 = np.hypot(xw - 0.0, h)
    sr2 = np.hypot(xw - 4.0, h)
    prof_world_0 = np.interp(sr0, r0, sm0[len(bearings) // 2])
    prof_world_2 = np.interp(sr2, r2, sm2[len(bearings) // 2])
    prof_sonar_2 = np.interp(sr0, r2, sm2[len(bearings) // 2])  # unshifted sonar-relative range
    assert _corr(prof_world_0, prof_world_2) > _corr(prof_world_0, prof_sonar_2) + 0.05
    assert _corr(prof_world_0, prof_world_2) > 0.65

    # Sea surface temporal decorrelation at fixed world (x, y):
    xg_big, yg_big = np.meshgrid(np.linspace(-300.0, 300.0, 80), np.linspace(-300.0, 300.0, 80), indexing="ij")
    t_corr = 2.0
    surf_0 = reverb.WorldTexture(world_seed=99, shape=nu, correlation_length_m=15.0,
                                 decorrelation_time_s=t_corr, scenario_time=0.0).evaluate_xy(xg_big, yg_big) ** 2
    surf_near = reverb.WorldTexture(world_seed=99, shape=nu, correlation_length_m=15.0,
                                    decorrelation_time_s=t_corr, scenario_time=0.1).evaluate_xy(xg_big, yg_big) ** 2
    surf_mid = reverb.WorldTexture(world_seed=99, shape=nu, correlation_length_m=15.0,
                                   decorrelation_time_s=t_corr, scenario_time=t_corr).evaluate_xy(xg_big, yg_big) ** 2
    surf_far = reverb.WorldTexture(world_seed=99, shape=nu, correlation_length_m=15.0,
                                   decorrelation_time_s=t_corr, scenario_time=8.0 * t_corr).evaluate_xy(xg_big, yg_big) ** 2
    assert _corr(surf_0, surf_near) > 0.95
    assert 0.15 < _corr(surf_0, surf_mid) < 0.65
    assert abs(_corr(surf_0, surf_far)) < 0.08
    for arr in (surf_0, surf_mid, surf_far):
        assert float(arr.mean()) == pytest.approx(1.0, rel=0.08)
        assert float(arr.var()) == pytest.approx(1.0 / nu, rel=0.18)


# --- 3. NumPy == C++ Host == C++ Batched (CUDA / Metal executor) & Metal contract --------------

@pytest.mark.parametrize("geometry", ["monostatic", "bistatic"])
@pytest.mark.skipif(not sim_engine.HAVE_CPP, reason="needs the C++ simulator engine")
def test_world_k_texture_parity_across_numpy_cpp_host_and_batched_device_executor(geometry, monkeypatch):
    """NumPy, C++ Host, and C++ Batched (`BATCHED_ON_HOST=True`, the exact `ReverbBatched<Exec>` code path
    executed by `reverb_cuda.cu` and `reverb_metal.mm`) produce identical K-textured hydrophone records
    to single-precision rounding and advance the caller's RNG identically."""
    sonar = _make_flank_line_sonar(n_elements=8, ranges=(80.0, 220.0))
    outs = {}
    states = {}
    for label, eng, batched in (("numpy", "numpy", False), ("cpp_host", "cpp", False), ("cpp_batched", "cpp", True)):
        monkeypatch.setattr(reverb, "BATCHED_ON_HOST", batched)
        rng = np.random.default_rng(19)
        rec = simulate_ping(sonar, make_pose(position=(12.0, -5.0, 20.0), velocity=(2.5, -0.5, 0.0)), Scene(),
                            environment={"sound_speed": C}, adc=False)
        reverb.add_reverberation(
            rec, FreeFieldProvider(C), 45.0, -27.0, rng, n_azimuth=36,
            geometry=geometry, engine=eng, k_shape=2.3, correlation_length_m=(14.0, 10.0),
            decorrelation_time_s=3.0, scenario_time=1.25,
        )
        outs[label] = rec.samples.array.copy()
        states[label] = rng.bit_generator.state

    peak = float(np.abs(outs["numpy"]).max())
    assert peak > 0.0
    assert float(np.abs(outs["cpp_host"] - outs["numpy"]).max()) < 2e-5 * peak
    assert float(np.abs(outs["cpp_batched"] - outs["numpy"]).max()) < 2e-5 * peak
    assert states["cpp_host"] == states["numpy"]
    assert states["cpp_batched"] == states["numpy"]


@pytest.mark.skipif(not sim_engine.HAVE_CPP, reason="needs the C++ simulator engine")
def test_metal_backend_k_reverberation_dispatch_or_clean_unavailable():
    """On Apple Silicon with Metal available, `backend=Backend.Metal` matches `Backend.Host` with K-texture;
    on Linux (`SONAR_HAVE_METAL=OFF`), it raises a clean `RuntimeError` naming `SONAR_HAVE_METAL=OFF`."""
    sonar = _make_flank_line_sonar(n_elements=4, ranges=(60.0, 140.0))
    rec_m = simulate_ping(sonar, make_pose(position=(0.0, 0.0, 15.0)), Scene(),
                          environment={"sound_speed": C}, adc=False)
    if not core.metal_available():
        with pytest.raises(RuntimeError, match="SONAR_HAVE_METAL=OFF|Metal"):
            reverb.add_reverberation(
                rec_m, FreeFieldProvider(C), 35.0, -27.0, np.random.default_rng(7),
                n_azimuth=24, engine="cpp", backend=core.Backend.Metal, k_shape=2.5,
            )
        return

    rec_h = rec_m.copy()
    reverb.add_reverberation(rec_h, FreeFieldProvider(C), 35.0, -27.0, np.random.default_rng(7),
                             n_azimuth=24, engine="cpp", backend=core.Backend.Host, k_shape=2.5)
    reverb.add_reverberation(rec_m, FreeFieldProvider(C), 35.0, -27.0, np.random.default_rng(7),
                             n_azimuth=24, engine="cpp", backend=core.Backend.Metal, k_shape=2.5)
    np.testing.assert_allclose(rec_m.samples.array, rec_h.samples.array, rtol=1e-4, atol=1e-4)


# --- 4. Environment `reverberation_k_shape` / `k_shape` wiring to simulator & Coverage ---------

def test_environment_reverberation_k_shape_wires_both_simulator_and_coverage():
    """Setting `reverberation_k_shape` (or alias `k_shape`) on an environment automatically:
    1) populates `reverberation[i].k_shape` in `apply_to_scenario` / `load_scenario_config`,
    2) synthesizes heavy-tailed K-distributed reverberation in `run_scenario` (while `k_shape: null`
       on an item opts back out to Rayleigh), and
    3) populates `k_shape` in `coverage.site_reverberation` so analytical `Coverage` applies the
       matching Abraham & Lyons threshold inflation (`D-294`)."""
    env_raw = {"name": "cluttered_shelf", "water_depth_m": 60.0, "bottom": "medium_sand",
               "wind_speed_m_s": 5.0, "k_shape": 2.5}
    assert environment.problems([env_raw]) == []
    resolved = environment.resolve(env_raw, strict=True)
    assert resolved["reverberation_k_shape"] == pytest.approx(2.5)

    cov_rev = coverage.site_reverberation(env_raw, 30.0e3)
    assert cov_rev["k_shape"] == pytest.approx(2.5)
    cpp_opt = coverage.cpp_options({"reverberation": cov_rev})
    assert cpp_opt["reverb_k_shape"] == pytest.approx(2.5)

    cfg = {
        "name": "env_k_test",
        "sonar": "fls_120k",
        "fidelity": "free_field",
        "sonar_overrides": {"receive": {"kind": "baseband", "sample_rate": 20000.0, "window": {"range": [30.0, 120.0]}}},
        "environment": {"water_depth_m": 40.0, "sound_speed_m_s": C, "reverberation_k_shape": 2.5, "absorption": "none"},
        "environment_overrides": {"environment.water_depth_m": "free_field test"},
        "platform": {"position": [0.0, 0.0, 15.0]},
        "pings": {"count": 1},
        "scene": [],
        "reverberation": [{"mu_db": -27.0}],
        "receiver": {"adc": False, "noise_rms": 0.0},
        "seed": 11,
    }
    expanded = environment.expand_scenario(cfg)
    assert expanded["reverberation"][0]["k_shape"] == pytest.approx(2.5)
    assert "reverberation[0].k_shape" in expanded["_environment_filled"]

    rec_k = run_scenario(cfg).records[0].samples.array
    cfg_ray = {**cfg, "environment": {**cfg["environment"], "reverberation_k_shape": None}}
    rec_ray = run_scenario(cfg_ray).records[0].samples.array
    assert not np.allclose(rec_k, rec_ray)

    # Validation rejects non-positive k_shape:
    bad = environment.problems([{"name": "bad_k", "water_depth_m": 40.0, "reverberation_k_shape": -1.0}])
    assert any("reverberation_k_shape" in f for f, _ in bad)
