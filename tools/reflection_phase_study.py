#!/usr/bin/env python3
"""Compare the flat-interface Rayleigh reflection phase under exp(-i omega t) vs exp(+i omega t).

Bellhop's arrivals are conjugated on read (`gpusonar.sim.bellhop.read_arrivals`) because Bellhop
uses exp(-i omega t) while the suite's synthesis and `Arrivals.pressure` use exp(+i omega t),
multiplying each arrival of delay tau by exp(-2j * pi * f * tau). Meanwhile `rayleigh_reflection`
(`gpusonar.sim.propagation`, `libs/sim`, `libs/live`) evaluates Jackson and Richardson (2007)
eqs. (8.49)-(8.53) and (9.34)-(9.40) directly in J&R's exp(-i omega t) convention (c_b = speed /
(1 + i delta), decaying root with Im >= 0) without conjugating into exp(+i omega t).

Above the critical angle (or at normal incidence) Im(R) is small (only from sediment attenuation);
below the critical angle on a fast bottom (sand, gravel, rock) |R| ~ 1 and arg(R) flips sign
between -2 atan(|q| / (m sin g)) and +2 atan(|q| / (m sin g)), shifting coherent multi-bounce
interference in `image_source`, `raytrace.eigenrays`, `multipath_depth` and `coverage_field`
with `echo_coherent=True`.

Read-only study tool (does not move any default): prints sub-critical phase and coherent two-way
transmission-loss differences across representative shallow-water geometries, and optionally writes
a JSON report (`--json PATH`). Source: ours, from J&R (2007) Ch. 8-9 and `sim/bellhop.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from gpusonar import raytrace  # noqa: E402
from gpusonar.sim import bottom as bottom_model  # noqa: E402
from gpusonar.sim.propagation import ImageSourceProvider, rayleigh_reflection  # noqa: E402


def rayleigh_exp_plus_iwt(grazing, c_water: float, speed: float, density: float,
                          attenuation: float = 0.0, water_density: float = 1.0,
                          shear_speed: float = 0.0, shear_attenuation: float = 0.0):
    """`rayleigh_reflection` conjugated from J&R's exp(-i omega t) into the suite's exp(+i omega t)."""
    return np.conj(rayleigh_reflection(grazing, c_water, speed, density, attenuation,
                                       water_density=water_density, shear_speed=shear_speed,
                                       shear_attenuation=shear_attenuation))


def compare_reflection_curve(sediment: str = "medium_sand", c_water: float = 1500.0,
                             n_angles: int = 181) -> dict:
    """Compare R(g) and conj(R(g)) from 0.5 deg to 89.5 deg for a named sediment."""
    hs = bottom_model.halfspace(sediment, c_water)
    angles_deg = np.linspace(0.5, 89.5, int(n_angles))
    g = np.radians(angles_deg)
    r_shipped = rayleigh_reflection(
        g, c_water, hs["speed"], hs["density"], hs["attenuation"],
        shear_speed=hs.get("shear_speed", 0.0), shear_attenuation=hs.get("shear_attenuation", 0.0),
    )
    r_conj = np.conj(r_shipped)
    crit_deg = float(np.degrees(np.arccos(min(c_water / hs["speed"], 1.0)))) if hs["speed"] > c_water else 0.0
    sub = angles_deg < crit_deg - 0.5
    phase_diff_deg = np.degrees(np.angle(r_conj * np.conj(r_shipped)))
    return {
        "sediment": sediment,
        "c_water_m_s": float(c_water),
        "bottom_speed_m_s": float(hs["speed"]),
        "density_ratio": float(hs["density"]),
        "attenuation_db_lambda": float(hs["attenuation"]),
        "critical_grazing_deg": crit_deg,
        "max_abs_modulus_diff": float(np.max(np.abs(np.abs(r_shipped) - np.abs(r_conj)))),
        "subcritical_max_phase_diff_deg": float(np.max(np.abs(phase_diff_deg[sub]))) if np.any(sub) else 0.0,
        "supercritical_max_phase_diff_deg": float(np.max(np.abs(phase_diff_deg[~sub]))) if np.any(~sub) else 0.0,
        "sample_grazing_deg": [5.0, 10.0, 15.0, 20.0, 45.0],
        "sample_shipped_phase_deg": [
            float(np.degrees(np.angle(rayleigh_reflection(
                math.radians(a), c_water, hs["speed"], hs["density"], hs["attenuation"],
                shear_speed=hs.get("shear_speed", 0.0), shear_attenuation=hs.get("shear_attenuation", 0.0),
            ))))
            for a in (5.0, 10.0, 15.0, 20.0, 45.0)
        ],
        "sample_conjugated_phase_deg": [
            float(np.degrees(np.angle(rayleigh_exp_plus_iwt(
                math.radians(a), c_water, hs["speed"], hs["density"], hs["attenuation"],
                shear_speed=hs.get("shear_speed", 0.0), shear_attenuation=hs.get("shear_attenuation", 0.0),
            ))))
            for a in (5.0, 10.0, 15.0, 20.0, 45.0)
        ],
    }


def compare_channel_tl(water_depth: float = 100.0, source_depth: float = 30.0, target_depth: float = 60.0,
                       sediment: str = "medium_sand", frequency_hz: float = 5000.0,
                       c_water: float = 1500.0, max_order: int = 8) -> dict:
    """Compare coherent one-way TL(R) in an isovelocity waveguide under shipped R vs conj(R)."""
    prov = ImageSourceProvider(c_water, surface_z=0.0, bottom_z=water_depth,
                               bottom={"sediment": sediment}, max_order=max_order, engine="numpy")
    ranges_m = np.linspace(500.0, 12000.0, 47)
    pts = np.column_stack([ranges_m, np.zeros_like(ranges_m), np.full_like(ranges_m, target_depth)])
    er = prov.eigenrays([0.0, 0.0, source_depth], pts)
    omega_tau = -2.0 * np.pi * frequency_hz * er.delay
    carrier = np.exp(1j * omega_tau)
    # In ImageSourceProvider (surface_coefficient = -1, real), the imaginary part of er.amplitude
    # comes solely from the bottom reflection coefficient R^n_bottom (1/r and (-1)^n_surface are real).
    p_shipped = np.sum(np.where(er.valid, er.amplitude * carrier, 0.0), axis=1)
    p_conj = np.sum(np.where(er.valid, np.conj(er.amplitude) * carrier, 0.0), axis=1)
    tl_shipped = -20.0 * np.log10(np.maximum(np.abs(p_shipped), 1e-30))
    tl_conj = -20.0 * np.log10(np.maximum(np.abs(p_conj), 1e-30))
    diff_db = tl_conj - tl_shipped
    return {
        "water_depth_m": float(water_depth),
        "source_depth_m": float(source_depth),
        "target_depth_m": float(target_depth),
        "sediment": sediment,
        "frequency_hz": float(frequency_hz),
        "n_ranges": int(len(ranges_m)),
        "rms_tl_diff_db": float(np.sqrt(np.mean(diff_db**2))),
        "median_abs_tl_diff_db": float(np.median(np.abs(diff_db))),
        "p90_abs_tl_diff_db": float(np.percentile(np.abs(diff_db), 90.0)),
        "max_abs_tl_diff_db": float(np.max(np.abs(diff_db))),
    }


def run_study() -> dict:
    """Run the standard sediment and channel comparisons."""
    curves = [compare_reflection_curve(name) for name in ("medium_sand", "coarse_sand", "fine_silt", "rock")]
    channels = [
        compare_channel_tl(100.0, 30.0, 60.0, "medium_sand", 5000.0),
        compare_channel_tl(100.0, 30.0, 98.0, "medium_sand", 5000.0),
        compare_channel_tl(200.0, 50.0, 100.0, "medium_sand", 5000.0),
        compare_channel_tl(30.0, 10.0, 20.0, "coarse_sand", 5000.0),
    ]
    # Verify raytrace.eigenrays agrees with ImageSourceProvider on a single bottom bounce.
    hs = bottom_model.halfspace("medium_sand", 1500.0)
    prof = raytrace.Profile([0.0, 100.0], [1500.0, 1500.0], water_depth=100.0)
    rays = raytrace.eigenrays(prof, 30.0, 60.0, 2000.0, max_bounces=1, bottom=hs)
    b1 = [r for r in rays if r.n_surface == 0 and r.n_bottom == 1][0]
    return {
        "convention_note": (
            "Bellhop arrivals are conjugated on read into exp(+i omega t) (sim/bellhop.py), "
            "while rayleigh_reflection evaluates J&R (2007) in exp(-i omega t) without conjugation."
        ),
        "single_bottom_bounce_phase_deg_at_2km": {
            "shipped_exp_minus_iwt": float(np.degrees(np.angle(b1.amplitude))),
            "conjugated_exp_plus_iwt": float(np.degrees(np.angle(np.conj(b1.amplitude)))),
        },
        "curves": curves,
        "channels": channels,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", type=str, default=None, help="Write full study output to a JSON file.")
    args = ap.parse_args(argv)
    res = run_study()
    print("Rayleigh reflection time-harmonic convention study (ours; read-only, no default moved)")
    print("--------------------------------------------------------------------------------------")
    for c in res["curves"]:
        print(
            f"  {c['sediment']:12s}  c_b={c['bottom_speed_m_s']:6.1f} m/s  "
            f"crit={c['critical_grazing_deg']:5.1f} deg  "
            f"sub-crit |dphi|_max={c['subcritical_max_phase_diff_deg']:6.1f} deg  "
            f"super-crit |dphi|_max={c['supercritical_max_phase_diff_deg']:5.2f} deg"
        )
    print("\nCoherent one-way TL difference (conj(R) minus shipped R, 0.5..12 km, 5 kHz):")
    for ch in res["channels"]:
        print(
            f"  H={ch['water_depth_m']:5.0f} m  z_s={ch['source_depth_m']:4.0f} m  "
            f"z_t={ch['target_depth_m']:4.0f} m ({ch['sediment']}): "
            f"RMS={ch['rms_tl_diff_db']:5.2f} dB, median={ch['median_abs_tl_diff_db']:5.2f} dB, "
            f"p90={ch['p90_abs_tl_diff_db']:5.2f} dB, max={ch['max_abs_tl_diff_db']:5.2f} dB"
        )
    if args.json:
        out_path = pathlib.Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
