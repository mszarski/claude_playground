#!/usr/bin/env python3
"""Runnable demonstration of spatially and ping-to-ping correlated K-distributed reverberation (D-371).

Compares Rayleigh (nu = inf) against heavy-tailed world-frame K-distributed (nu = 2.5) reverberation
across simulated hydrophone records processed by `LiveChain` (pulse compression, beamforming, and CFAR):
  1. Unbiased mean reverberation power (0.00 dB theoretical bias).
  2. Post-beamforming intensity scintillation index sigma_I^2 / mu_I^2 vs 1 + 2 / nu.
  3. Empirical post-beamforming tail inflation vs Abraham and Lyons (2002) analytical Sommerfeld
     threshold inflation (`gpusonar.sonar_equation.k_threshold_inflation_db`), plus `LiveChain` CFAR
     false-alarm counts under Rayleigh vs K-distributed clutter.
  4. World-frame ping-to-ping seabed clutter persistence under platform motion vs sea-surface swell
     temporal decorrelation (`decorrelation_time_s`).
"""

from __future__ import annotations

import argparse
import numpy as np

from gpusonar.live import LiveChain
from gpusonar.sim import FreeFieldProvider, Scene, engine as sim_engine, make_pose, reverb, simulate_ping
from gpusonar.sonar import SonarModel
from gpusonar.sonar_equation import k_threshold_inflation_db

SOUND_SPEED = 1500.0


def build_flank_demo_sonar() -> SonarModel:
    """24-element baffled flank array (15 kHz centre, 3 kHz LFM chirp, 120 deg horizontal sector)."""
    fc = 15.0e3
    pitch = 0.5 * (SOUND_SPEED / fc)
    return SonarModel.from_config({
        "name": "flank_24_demo",
        "mode": "flank",
        "nominal_sound_speed": SOUND_SPEED,
        "fov": {"horizontal_deg": 120.0, "vertical_deg": 60.0, "tilt_up_deg": 0.0},
        "array": {
            "layout": "uniform_line",
            "count": 24,
            "pitch": pitch,
            "axis": [1.0, 0.0, 0.0],
            "boresight": [0.0, 1.0, 0.0],
        },
        "transmit": {
            "kind": "point",
            "lever_arm": [0.0, 0.0, 0.0],
            "waveform": {
                "type": "lfm",
                "f_start": 13.5e3,
                "f_stop": 16.5e3,
                "duration": 5.0e-3,
                "window_alpha": 0.1,
                "source_level_db_rms": 195.0,
            },
        },
        "receive": {
            "kind": "baseband",
            "sample_rate": 12.0e3,
            "window": {"range": [120.0, 420.0]},
            "sensitivity_db": -190.0,
            "gain_db": 20.0,
            "adc_bits": 24,
            "adc_full_scale": 5.0,
        },
    })


def run_demo(n_pings: int = 16, k_shape: float = 2.5) -> dict:
    sonar = build_flank_demo_sonar()
    live_eng = "cpp" if sim_engine.HAVE_CPP else "python"
    chain_cfg = {
        "engine": live_eng,
        "backend": "host",
        "look": "starboard",
        "bearings_deg": [-40.0, 40.0, 2.0],
        "cell_statistic": "mean",
        "range_cell_m": 0.18,
        "min_snr_db": 0.0,
        "cfar": {"pfa": 1.0e-3, "guard_m": 6.0, "train_m": 30.0},
    }

    # Compensated P_fa that raises a Rayleigh CA-CFAR threshold by k_threshold_inflation_db(k_shape, 1e-3):
    inflation_db = k_threshold_inflation_db(k_shape, pfa=1.0e-3)
    compensated_pfa = float(np.exp(-(-np.log(1.0e-3)) * (10.0 ** (inflation_db / 10.0))))
    comp_chain_cfg = {**chain_cfg, "cfar": {**chain_cfg["cfar"], "pfa": compensated_pfa}}

    results = {}
    maps_by_mode = {}
    ranges_out = None
    for mode, ks, cfgs in (
        ("rayleigh", None, [("uncompensated", chain_cfg)]),
        ("k_clutter", k_shape, [("uncompensated", chain_cfg), ("al2002_inflated", comp_chain_cfg)]),
    ):
        chains = {label: LiveChain(c) for label, c in cfgs}
        det_counts = {label: [] for label, _ in cfgs}
        power_maps = []
        for p in range(n_pings):
            t_s = 0.5 * p
            rec = simulate_ping(
                sonar,
                make_pose(position=(2.0 * t_s, 0.0, 20.0), velocity=(2.0, 0.0, 0.0)),
                Scene(),
                environment={"sound_speed": SOUND_SPEED},
                sequence=p,
                time_ns=1_700_000_000_000_000_000 + int(round(t_s * 1e9)),
                scenario_time=t_s,
                adc=False,
            )
            reverb.add_reverberation(
                rec,
                FreeFieldProvider(SOUND_SPEED),
                45.0,
                -27.0,
                np.random.default_rng(500 + p),
                k_shape=ks,
                correlation_length_m=30.0,
                scenario_time=t_s,
                band_taper=True,
            )
            for idx_c, (label, ch) in enumerate(chains.items()):
                rep = ch.process(rec.copy())
                det_counts[label].append(len(rep["detections"]))
                if idx_c == 0:
                    power_maps.append(np.asarray(ch.last["power"], dtype=np.float64))
                    ranges_out = np.asarray(ch.last["ranges"], dtype=np.float64)
        maps_by_mode[mode] = np.stack(power_maps, axis=0)
        results[mode] = {k: float(np.mean(v)) for k, v in det_counts.items()}

    # Detrend against separable [bearing] x [range] ensemble profile (>650 looks/bin) to inspect single-look intensity:
    keep = (ranges_out >= 150.0) & (ranges_out <= 390.0)
    ray_sub = maps_by_mode["rayleigh"][:, :, keep]
    prof_r = np.maximum(np.mean(ray_sub, axis=(0, 1)), 1e-30)
    prof_b = np.maximum(np.mean(ray_sub / prof_r[None, None, :], axis=(0, 2)), 1e-30)
    ref_2d = prof_b[:, None] * prof_r[None, :]
    i_ray = (ray_sub / ref_2d[None, :, :]).ravel()
    i_k = (maps_by_mode["k_clutter"][:, :, keep] / ref_2d[None, :, :]).ravel()
    power_bias_db = 10.0 * np.log10(float(np.mean(i_k)) / float(np.mean(i_ray)))
    i_ray /= float(np.mean(i_ray))
    i_k /= float(np.mean(i_k))

    scint_ray = float(np.mean(i_ray ** 2) - 1.0)
    scint_k = float(np.mean(i_k ** 2) - 1.0)
    emp_infl_1e3 = 10.0 * np.log10(float(np.quantile(i_k, 0.999)) / float(np.quantile(i_ray, 0.999)))

    # World-frame seabed persistence vs sea-surface swell decorrelation:
    xg, yg = np.meshgrid(np.linspace(50.0, 350.0, 60), np.linspace(120.0, 380.0, 60), indexing="ij")
    bed_t0 = reverb.WorldTexture(world_seed=7, shape=k_shape, correlation_length_m=15.0,
                                 decorrelation_time_s=None, scenario_time=0.0).evaluate_xy(xg, yg) ** 2
    bed_t4 = reverb.WorldTexture(world_seed=7, shape=k_shape, correlation_length_m=15.0,
                                 decorrelation_time_s=None, scenario_time=4.0).evaluate_xy(xg, yg) ** 2
    surf_t0 = reverb.WorldTexture(world_seed=7, shape=k_shape, correlation_length_m=15.0,
                                  decorrelation_time_s=2.0, scenario_time=0.0).evaluate_xy(xg, yg) ** 2
    surf_t4 = reverb.WorldTexture(world_seed=7, shape=k_shape, correlation_length_m=15.0,
                                  decorrelation_time_s=2.0, scenario_time=4.0).evaluate_xy(xg, yg) ** 2

    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        a0, b0 = a.ravel() - a.mean(), b.ravel() - b.mean()
        return float(np.dot(a0, b0) / np.sqrt(np.dot(a0, a0) * np.dot(b0, b0)))

    summary = {
        "k_shape": k_shape,
        "live_engine": live_eng,
        "power_bias_db": power_bias_db,
        "scintillation_rayleigh": scint_ray,
        "scintillation_k": scint_k,
        "scintillation_k_theory": 1.0 + 2.0 / k_shape,
        "inflation_1e3_empirical_db": emp_infl_1e3,
        "inflation_1e3_theory_db": inflation_db,
        "cfar_hits_per_ping_rayleigh": results["rayleigh"]["uncompensated"],
        "cfar_hits_per_ping_k_uncompensated": results["k_clutter"]["uncompensated"],
        "cfar_hits_per_ping_k_inflated": results["k_clutter"]["al2002_inflated"],
        "world_corr_seabed_dt4s": _corr(bed_t0, bed_t4),
        "world_corr_surface_dt4s": _corr(surf_t0, surf_t4),
    }

    print(f"=== K-Distributed Reverberation Texture Demo (nu = {k_shape}, LiveChain engine = {live_eng}) ===")
    print(f"Mean reverberation power bias (K vs Rayleigh): {power_bias_db:+.3f} dB (theory: 0.000 dB)")
    print(f"Post-beamforming scintillation sigma_I^2/mu_I^2:")
    print(f"  Rayleigh (nu = inf): {scint_ray:.3f} (theory: 1.000)")
    print(f"  K-clutter (nu = {k_shape}): {scint_k:.3f} (theory: {1.0 + 2.0 / k_shape:.3f})")
    print(f"99.9th-percentile (P_fa = 1e-3) tail inflation above Rayleigh:")
    print(f"  Empirical beamformed map: +{emp_infl_1e3:.2f} dB | Abraham & Lyons (2002): +{inflation_db:.2f} dB")
    print("LiveChain CA-CFAR false alarms / ping (nominal P_fa = 1e-3):")
    print(f"  Rayleigh background:                    {summary['cfar_hits_per_ping_rayleigh']:.2f} / ping")
    print(f"  K-clutter (uncompensated Rayleigh CFAR): {summary['cfar_hits_per_ping_k_uncompensated']:.2f} / ping")
    print(f"  K-clutter (+{inflation_db:.2f} dB A&L inflation):    {summary['cfar_hits_per_ping_k_inflated']:.2f} / ping")
    print("World-frame ping-to-ping correlation at fixed (x, y) after dt = 4.0 s:")
    print(f"  Static seabed (decorrelation_time_s = inf): {summary['world_corr_seabed_dt4s']:.4f}")
    print(f"  Sea surface   (decorrelation_time_s = 2 s): {summary['world_corr_surface_dt4s']:.4f}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pings", type=int, default=16, help="Number of pings to simulate (default: 16)")
    parser.add_argument("--k-shape", type=float, default=2.5, help="K-distribution shape parameter nu (default: 2.5)")
    args = parser.parse_args()
    run_demo(n_pings=args.pings, k_shape=args.k_shape)


if __name__ == "__main__":
    main()
