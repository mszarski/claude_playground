#!/usr/bin/env python3
"""Verify the flat-interface Rayleigh reflection phase in exp(+i omega t) vs legacy exp(-i omega t) (D-272).

Since D-272, `rayleigh_reflection` (`gpusonar.sim.propagation`, `libs/sim`, `libs/live`) and
`bellhop.read_arrivals` / `bellhop3d.read_arrivals3d` use the suite's exp(+i omega t) time convention
(where travel delay tau carries exp(-2j * pi * f * tau) and sub-critical total internal reflection has
phase advance +Phi > 0, i.e. cos(omega (t - tau) + Phi)). Opt-in `convention="legacy_d36"`
(`propagation.reflection_phase: legacy_d36`) reproduces the pre-D-272 Jackson & Richardson exp(-i omega t)
sign (-Phi).

Includes an exact 3-D lossless Pekeris normal-mode Helmholtz reference (whose trapped-mode eigenvalue
equation tan(k_wz H) + m k_wz / gamma = 0 is purely real and independent of exp(+-i omega t)) showing
that `exp_plus_iwt` matches the exact waveguide coherent TL within ~0.59 dB median (lateral-wave O(1/kH)
residual), whereas `legacy_d36` is off by 3.8-4.4 dB median and >22 dB at interference nulls.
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


def compare_reflection_curve(sediment: str = "medium_sand", c_water: float = 1500.0,
                             n_angles: int = 181) -> dict:
    """Compare default exp(+i omega t) R(g) against legacy_d36 exp(-i omega t) from 0.5 to 89.5 deg."""
    hs = bottom_model.halfspace(sediment, c_water)
    angles_deg = np.linspace(0.5, 89.5, int(n_angles))
    g = np.radians(angles_deg)
    r_default = rayleigh_reflection(
        g, c_water, hs["speed"], hs["density"], hs["attenuation"],
        shear_speed=hs.get("shear_speed", 0.0), shear_attenuation=hs.get("shear_attenuation", 0.0),
        convention="exp_plus_iwt",
    )
    r_legacy = rayleigh_reflection(
        g, c_water, hs["speed"], hs["density"], hs["attenuation"],
        shear_speed=hs.get("shear_speed", 0.0), shear_attenuation=hs.get("shear_attenuation", 0.0),
        convention="legacy_d36",
    )
    crit_deg = float(np.degrees(np.arccos(min(c_water / hs["speed"], 1.0)))) if hs["speed"] > c_water else 0.0
    sub = angles_deg < crit_deg - 0.5
    phase_diff_deg = np.degrees(np.angle(r_default * np.conj(r_legacy)))
    return {
        "sediment": sediment,
        "c_water_m_s": float(c_water),
        "bottom_speed_m_s": float(hs["speed"]),
        "density_ratio": float(hs["density"]),
        "attenuation_db_lambda": float(hs["attenuation"]),
        "critical_grazing_deg": crit_deg,
        "max_abs_modulus_diff": float(np.max(np.abs(np.abs(r_default) - np.abs(r_legacy)))),
        "subcritical_max_phase_diff_deg": float(np.max(np.abs(phase_diff_deg[sub]))) if np.any(sub) else 0.0,
        "supercritical_max_phase_diff_deg": float(np.max(np.abs(phase_diff_deg[~sub]))) if np.any(~sub) else 0.0,
        "sample_grazing_deg": [5.0, 10.0, 15.0, 20.0, 45.0],
        "sample_default_phase_deg": [
            float(np.degrees(np.angle(rayleigh_reflection(
                math.radians(a), c_water, hs["speed"], hs["density"], hs["attenuation"],
                shear_speed=hs.get("shear_speed", 0.0), shear_attenuation=hs.get("shear_attenuation", 0.0),
                convention="exp_plus_iwt",
            ))))
            for a in (5.0, 10.0, 15.0, 20.0, 45.0)
        ],
        "sample_legacy_phase_deg": [
            float(np.degrees(np.angle(rayleigh_reflection(
                math.radians(a), c_water, hs["speed"], hs["density"], hs["attenuation"],
                shear_speed=hs.get("shear_speed", 0.0), shear_attenuation=hs.get("shear_attenuation", 0.0),
                convention="legacy_d36",
            ))))
            for a in (5.0, 10.0, 15.0, 20.0, 45.0)
        ],
    }


def compare_channel_tl(water_depth: float = 100.0, source_depth: float = 30.0, target_depth: float = 60.0,
                       sediment: str = "medium_sand", frequency_hz: float = 5000.0,
                       c_water: float = 1500.0, max_order: int = 8) -> dict:
    """Compare coherent one-way TL(R) in an isovelocity waveguide under default exp_plus_iwt vs legacy_d36."""
    ranges_m = np.linspace(500.0, 12000.0, 47)
    pts = np.column_stack([ranges_m, np.zeros_like(ranges_m), np.full_like(ranges_m, target_depth)])
    prov_def = ImageSourceProvider(c_water, surface_z=0.0, bottom_z=water_depth,
                                   bottom={"sediment": sediment}, max_order=max_order, engine="numpy")
    prov_leg = ImageSourceProvider(c_water, surface_z=0.0, bottom_z=water_depth,
                                   bottom={"sediment": sediment}, max_order=max_order, engine="numpy",
                                   reflection_phase="legacy_d36")
    er_def = prov_def.eigenrays([0.0, 0.0, source_depth], pts)
    er_leg = prov_leg.eigenrays([0.0, 0.0, source_depth], pts)
    carrier = np.exp(-2j * np.pi * frequency_hz * er_def.delay)
    p_def = np.sum(np.where(er_def.valid, er_def.amplitude * carrier, 0.0), axis=1)
    p_leg = np.sum(np.where(er_leg.valid, er_leg.amplitude * carrier, 0.0), axis=1)
    tl_def = -20.0 * np.log10(np.maximum(np.abs(p_def), 1e-30))
    tl_leg = -20.0 * np.log10(np.maximum(np.abs(p_leg), 1e-30))
    diff_db = tl_def - tl_leg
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


def pekeris_normal_mode_crosscheck(frequency_hz: float = 1000.0) -> dict:
    """Compare default exp_plus_iwt and legacy_d36 image sources against exact 3-D Pekeris normal modes."""
    from scipy.optimize import brentq
    from scipy.special import hankel2

    h, cw, cb, m = 100.0, 1500.0, 1600.0, 1.8
    omega = 2.0 * np.pi * float(frequency_hz)
    kw, kb = omega / cw, omega / cb

    def disp(km):
        kwz = np.sqrt(kw**2 - km**2)
        gamma = np.sqrt(km**2 - kb**2)
        return np.sin(kwz * h) * gamma + m * kwz * np.cos(kwz * h)

    grid = np.linspace(kb + 1e-9, kw - 1e-9, 200000)
    vals = disp(grid)
    idx = np.where(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]
    kms = [brentq(disp, grid[i], grid[i + 1], xtol=1e-14) for i in idx]

    zs, zr = 30.0, 50.0
    ranges = np.linspace(2500.0, 4000.0, 51)
    p_modes = np.zeros_like(ranges, dtype=complex)
    for km in kms:
        kwz = np.sqrt(kw**2 - km**2)
        gamma = np.sqrt(km**2 - kb**2)
        norm_sq = 0.5 * (h - np.sin(2.0 * kwz * h) / (2.0 * kwz)) + (np.sin(kwz * h) ** 2) / (2.0 * m * gamma)
        psi_s = np.sin(kwz * zs) / np.sqrt(norm_sq)
        psi_r = np.sin(kwz * zr) / np.sqrt(norm_sq)
        p_modes += -1j * np.pi * psi_s * psi_r * hankel2(0, km * ranges)
    tl_modes = -20.0 * np.log10(np.abs(p_modes))

    pts = np.column_stack([ranges, np.zeros_like(ranges), np.full_like(ranges, zr)])
    bottom = {"speed": cb, "density": m, "attenuation": 0.0}
    er_def = ImageSourceProvider(cw, 0.0, h, bottom=bottom, max_order=200, engine="numpy").eigenrays([0.0, 0.0, zs], pts)
    er_leg = ImageSourceProvider(cw, 0.0, h, bottom=bottom, max_order=200, engine="numpy",
                                 reflection_phase="legacy_d36").eigenrays([0.0, 0.0, zs], pts)
    carrier = np.exp(-2j * np.pi * frequency_hz * er_def.delay)
    tl_def = -20.0 * np.log10(np.abs(np.sum(er_def.amplitude * carrier, axis=1)))
    tl_leg = -20.0 * np.log10(np.abs(np.sum(er_leg.amplitude * carrier, axis=1)))
    return {
        "frequency_hz": float(frequency_hz),
        "n_trapped_modes": len(kms),
        "default_exp_plus_iwt_median_err_db": float(np.median(np.abs(tl_def - tl_modes))),
        "default_exp_plus_iwt_rms_err_db": float(np.sqrt(np.mean((tl_def - tl_modes) ** 2))),
        "legacy_d36_median_err_db": float(np.median(np.abs(tl_leg - tl_modes))),
        "legacy_d36_rms_err_db": float(np.sqrt(np.mean((tl_leg - tl_modes) ** 2))),
    }


def run_study() -> dict:
    """Run the standard sediment, channel, and exact Pekeris normal-mode comparisons."""
    curves = [compare_reflection_curve(name) for name in ("medium_sand", "coarse_sand", "fine_silt", "rock")]
    channels = [
        compare_channel_tl(100.0, 30.0, 60.0, "medium_sand", 5000.0),
        compare_channel_tl(100.0, 30.0, 98.0, "medium_sand", 5000.0),
        compare_channel_tl(200.0, 50.0, 100.0, "medium_sand", 5000.0),
        compare_channel_tl(30.0, 10.0, 20.0, "coarse_sand", 5000.0),
    ]
    hs = bottom_model.halfspace("medium_sand", 1500.0)
    prof = raytrace.Profile([0.0, 100.0], [1500.0, 1500.0], water_depth=100.0)
    rays = raytrace.eigenrays(prof, 30.0, 60.0, 2000.0, max_bounces=1, bottom=hs)
    b1 = [r for r in rays if r.n_surface == 0 and r.n_bottom == 1][0]
    pekeris = pekeris_normal_mode_crosscheck(1000.0)
    return {
        "convention_note": (
            "Since D-272, rayleigh_reflection and bellhop.py/bellhop3d.py use exp(+i omega t) by default "
            "(+Phi sub-critical phase advance); reflection_phase='legacy_d36' reproduces pre-D-272 exp(-i omega t)."
        ),
        "single_bottom_bounce_phase_deg_at_2km": {
            "default_exp_plus_iwt": float(np.degrees(np.angle(b1.amplitude))),
            "legacy_d36_exp_minus_iwt": float(np.degrees(np.angle(np.conj(b1.amplitude)))),
        },
        "pekeris_1khz_modes": pekeris,
        "curves": curves,
        "channels": channels,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", type=str, default=None, help="Write full study output to a JSON file.")
    args = ap.parse_args(argv)
    res = run_study()
    print("Rayleigh reflection time-harmonic convention study (D-272: default exp(+i omega t))")
    print("----------------------------------------------------------------------------------")
    pk = res["pekeris_1khz_modes"]
    print(
        f"  Exact 3-D Pekeris modes ({pk['n_trapped_modes']} modes @ {pk['frequency_hz']:.0f} Hz): "
        f"default median={pk['default_exp_plus_iwt_median_err_db']:.2f} dB (RMS {pk['default_exp_plus_iwt_rms_err_db']:.2f} dB) vs "
        f"legacy_d36 median={pk['legacy_d36_median_err_db']:.2f} dB (RMS {pk['legacy_d36_rms_err_db']:.2f} dB)"
    )
    for c in res["curves"]:
        print(
            f"  {c['sediment']:12s}  c_b={c['bottom_speed_m_s']:6.1f} m/s  "
            f"crit={c['critical_grazing_deg']:5.1f} deg  "
            f"sub-crit |dphi|_max={c['subcritical_max_phase_diff_deg']:6.1f} deg  "
            f"super-crit |dphi|_max={c['supercritical_max_phase_diff_deg']:5.2f} deg"
        )
    if args.json:
        out_path = pathlib.Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
