#!/usr/bin/env python3
"""Cumulative KMAH caustic phase shifts (1, 2, and 3 passages) and near-grazing gradient-duct cusp regularisation
in the `refracted` propagation tier (`D-366`: `sonar-qxbw` and `sonar-ljvs`), on both simulator engines (`numpy`, `cpp`).

Run:
    python3 examples/refracted_caustics_and_ducts.py [--out refracted_caustics_and_ducts.png]
"""
from __future__ import annotations

import argparse
import math
import numpy as np

from gpusonar.sim import engine as sim_engine
from gpusonar.sim import refraction as rf


BOTTOM = {"speed": 1650.0, "density": 1.9, "attenuation": 0.8}


def run_channel_kmah_demo() -> list[dict]:
    """Sound-channel arrivals with m = 0, 1, 2, 3 caustic passages: (+j)^m = +1, +j, -1, -j in exp(+i omega t)."""
    profile = {"depth": [0.0, 30.0, 60.0], "speed": [1620.0, 1500.0, 1620.0]}
    zs, zr = 20.0, 20.0
    ranges = np.array([200.0, 500.0, 600.0, 900.0])
    pts = np.column_stack([ranges, np.zeros_like(ranges), np.full_like(ranges, zr)])
    engines = ("numpy", "cpp") if (sim_engine.HAVE_CPP and hasattr(sim_engine.core, "sim_refracted_solve")) else ("numpy",)

    by_eng = {}
    for eng in engines:
        prov_new = rf.RefractedProvider(1540.0, profile, bottom_z=60.0, bottom=BOTTOM, max_order=0, max_turns=5,
                                        frequency=1000.0, caustic_correction=True, engine=eng)
        prov_old = rf.RefractedProvider(1540.0, profile, bottom_z=60.0, bottom=BOTTOM, max_order=0, max_turns=5,
                                        frequency=1000.0, caustic_correction=False, engine=eng)
        by_eng[eng] = (prov_new.eigenrays([0.0, 0.0, zs], pts), prov_new.last,
                       prov_old.eigenrays([0.0, 0.0, zs], pts), prov_old.last)

    if len(engines) == 2:
        es_np, sol_np, _, _ = by_eng["numpy"]
        es_cpp, sol_cpp, _, _ = by_eng["cpp"]
        assert np.array_equal(sol_np["n_caustic"], sol_cpp["n_caustic"])
        assert np.max(np.abs(es_np.amplitude[es_np.valid] - es_cpp.amplitude[es_cpp.valid])) < 1e-12

    es_new, sol_new, es_old, _ = by_eng[engines[0]]
    rows = []
    # Pick one representative ray for each cumulative caustic count m in {0, 1, 2, 3}.
    for target_m in (0, 1, 2, 3):
        cand = np.flatnonzero(sol_new["n_caustic"] == target_m)
        j = int(cand[0])
        pt = int(sol_new["point"][j])
        slot = int(np.flatnonzero(np.isclose(es_new.delay[pt], sol_new["t"][j], rtol=0.0, atol=1e-12))[0])
        ph_new = float(np.degrees(np.angle(es_new.amplitude[pt, slot])))
        ph_old = float(np.degrees(np.angle(es_old.amplitude[pt, slot])))
        rows.append({
            "n_caustic": target_m,
            "range_m": float(ranges[pt]),
            "turns": int(sol_new["turns"][j]),
            "kmah_01": int(sol_new["kmah"][j]),
            "launch_deg": float(np.degrees(sol_new["a"][j])),
            "phase_old_deg": ph_old,
            "phase_new_deg": ph_new,
        })
    return rows


def run_duct_cusp_demo() -> dict:
    """Near-grazing surface gradient duct (1500 to 1530 m/s over 60 m; zs = zr = 10 m, f = 1 kHz) across R = 200..600 m."""
    profile = {"depth": [0.0, 60.0], "speed": [1500.0, 1530.0]}
    zs, zr, fc = 10.0, 10.0, 1000.0
    c_s, c_0, g = 1505.0, 1500.0, 0.5
    r_cusp = 2.0 * c_s * math.sqrt(1.0 - (c_0 / c_s) ** 2) / g
    ranges = np.linspace(200.0, 600.0, 81)
    pts = np.column_stack([ranges, np.zeros_like(ranges), np.full_like(ranges, zr)])
    engines = ("numpy", "cpp") if (sim_engine.HAVE_CPP and hasattr(sim_engine.core, "sim_refracted_solve")) else ("numpy",)

    levels = {}
    for corr, key in ((False, "unregularised_go"), (True, "regularised_d366")):
        per_eng = {}
        for eng in engines:
            prov = rf.RefractedProvider(c_s, profile, bottom_z=60.0, bottom=BOTTOM, max_order=1, max_turns=4,
                                        frequency=fc, caustic_correction=corr, engine=eng)
            es = prov.eigenrays([0.0, 0.0, zs], pts)
            coh_ns1 = np.zeros(len(ranges), dtype=complex)
            flagged = np.zeros(len(ranges), dtype=int)
            for i in range(len(ranges)):
                sel = es.valid[i] & (es.n_surface[i] == 1) & (es.n_bottom[i] == 0)
                coh_ns1[i] = np.sum(es.amplitude[i, sel] * np.exp(-2j * np.pi * fc * es.delay[i, sel]))
                flagged[i] = int(np.sum(es.caustic[i, sel]))
            per_eng[eng] = (np.abs(coh_ns1), flagged)
        if len(engines) == 2:
            assert np.max(np.abs(per_eng["numpy"][0] - per_eng["cpp"][0])) < 1e-12
            assert np.array_equal(per_eng["numpy"][1], per_eng["cpp"][1])
        levels[key] = per_eng[engines[0]]

    i_500 = int(np.argmin(np.abs(ranges - 500.0)))
    sparc_500 = 3.9808e-3  # SPARC 1 kHz wave-equation oracle amplitude at R = 500 m (D-343 / D-366, 1/R convention)
    go_500 = float(levels["unregularised_go"][0][i_500])
    wv_500 = float(levels["regularised_d366"][0][i_500])
    return {
        "r_cusp_m": r_cusp,
        "ranges_m": ranges,
        "go_amp": levels["unregularised_go"][0],
        "wv_amp": levels["regularised_d366"][0],
        "wv_flagged": levels["regularised_d366"][1],
        "sparc_500_amp": sparc_500,
        "go_500_err_db": 20.0 * math.log10(sparc_500 / go_500),
        "wv_500_err_db": 20.0 * math.log10(sparc_500 / wv_500),
    }


def main(out_png: str | None = None) -> dict:
    kmah_rows = run_channel_kmah_demo()
    duct = run_duct_cusp_demo()

    print("1. Sound-channel cumulative KMAH caustic phase shifts (exp(+i omega t) convention):")
    for r in kmah_rows:
        print(f"   m={r['n_caustic']} (turns={r['turns']}, end kmah={r['kmah_01']}) at R={r['range_m']:5.0f} m, "
              f"launch={r['launch_deg']:+6.2f} deg: phase before={r['phase_old_deg']:+6.1f} deg -> after={r['phase_new_deg']:+6.1f} deg")

    print(f"\n2. Surface gradient duct 1-bounce A3 Pearcey cusp (analytic R0 = {duct['r_cusp_m']:.2f} m, f = 1000 Hz):")
    print(f"   At R = 500 m vs SPARC wave oracle: before = {duct['go_500_err_db']:+.2f} dB (0 rays flagged) "
          f"-> after = {duct['wv_500_err_db']:+.2f} dB "
          f"({int(duct['wv_flagged'][int(np.argmin(np.abs(duct['ranges_m'] - 500.0)))])} rays flagged caustic=True)")

    if out_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)
        ms = [r["n_caustic"] for r in kmah_rows]
        axes[0].plot(ms, [r["phase_old_deg"] for r in kmah_rows], "o--", label="Before (0/1 end-sign kmah)")
        axes[0].plot(ms, [r["phase_new_deg"] for r in kmah_rows], "s-", label="After (cumulative n_caustic, D-366)")
        axes[0].set(title="Sound-Channel KMAH Phase Shift (+j)^m", xlabel="Cumulative caustic passages m",
                    ylabel="Caustic phase (deg, exp(+i omega t))", xticks=ms, ylim=(-135, 225))
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc="lower left", fontsize=8.5)

        r = duct["ranges_m"]
        axes[1].plot(r, 20.0 * np.log10(np.maximum(duct["go_amp"] * r, 1e-6)), "--", label="Unregularised GO (caustic_correction=False)")
        axes[1].plot(r, 20.0 * np.log10(np.maximum(duct["wv_amp"] * r, 1e-6)), "-", linewidth=2.0, label="Pearcey/Airy regularised (D-366 default)")
        axes[1].axvline(duct["r_cusp_m"], color="gray", linestyle=":", label=f"Analytic A3 cusp R0 = {duct['r_cusp_m']:.1f} m")
        axes[1].scatter([500.0], [20.0 * np.log10(duct["sparc_500_amp"] * 500.0)], color="crimson", zorder=5,
                        s=55, label="SPARC 1 kHz wave-equation oracle (500 m)")
        axes[1].set(title="Gradient-Duct 1-Surface-Bounce Cusp Level (re 1/R)",
                    xlabel="Horizontal range R (m)", ylabel="20 log10(|A_ns1| * R) (dB)")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="upper left", fontsize=8.0)
        fig.savefig(out_png, dpi=140)
        plt.close(fig)

    return {"kmah_rows": kmah_rows, "go_500_err_db": duct["go_500_err_db"], "wv_500_err_db": duct["wv_500_err_db"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="Optional output PNG path")
    main(ap.parse_args().out)
