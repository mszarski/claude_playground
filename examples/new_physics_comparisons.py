#!/usr/bin/env python3
"""Before/after tables for the sonar-z25q physics: rain noise, the Chen-Millero sound speed and the Jensen et al. (2011)
Table 1.3 seabed rows. Runs the example scenes of configs/scenarios (flank_rain_25mmh, flank_rain_100mmh,
flank_deep_chen_millero, flank_bottom_chalk, flank_bottom_moraine) and prints three short tables:

  1. Noise spectrum level (dB re 1 uPa^2/Hz) with and without rain at a few frequencies, the noise rise across the
     pulse band (4-6 kHz) and the matched-filter SNR of the target in the rain scene (it falls by the noise rise).
  2. Per seabed row: |R| at the scene's bottom-bounce grazing angle and the bottom-bounce echo level in the record
     relative to the direct echo (channel sum of the 32 hydrophones, matched filter).
  3. Sound speed at a few depths of the example cast by Chen-Millero (Wong and Zhu 1995), Del Grosso, Mackenzie and
     TEOS-10, and the one-way vertical travel time to 1000 m.

Everything is opt-in physics; no shipped scene changes. Takes about ten seconds on one core.

    PYTHONPATH=python python3 examples/new_physics_comparisons.py
"""

from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENES = ROOT / "configs" / "scenarios"
CAST = {"depth_m": [0.0, 50.0, 100.0, 200.0, 400.0, 700.0, 1000.0], "temperature_c": [20.0, 19.0, 15.0, 10.0, 7.0, 5.0, 4.5],
        "salinity_psu": [35.0, 35.0, 35.1, 35.0, 34.8, 34.6, 34.6]}
EQUATIONS = ("chen_millero", "del_grosso", "mackenzie", "teos10_poly", "leroy_2008")
SEABED_ROWS = ("medium_sand", "jensen_2011_moraine", "jensen_2011_chalk", "jensen_2011_limestone")


def _compressed_sum(record):
    """Matched filter (core.pulse_compress) of every hydrophone, summed (the broadside beam), 8x interpolated magnitude."""
    from gpusonar import _gpusonar as core
    rec = record.copy()
    core.pulse_compress(rec, window="none")
    x = np.asarray(rec.samples.array).sum(axis=0)
    n, up = len(x), 8
    spec, z = np.fft.fft(x), np.zeros(len(x) * up, complex)
    z[: n // 2], z[-(n - n // 2):] = spec[: n // 2], spec[n // 2:]
    return np.abs(np.fft.ifft(z)) * up, rec.samples.start_time, rec.samples.sample_rate * up


def target_snr_db(record, target_range_m: float, noise_ranges_m=(905.0, 1040.0), c: float = 1500.0) -> float:
    """Matched-filter SNR (dB) of the broadside beam: (peak^2 - noise) / noise, the peak within +-15 m of the target's
    two-way range, the noise the mean |y|^2 over `noise_ranges_m` (before the echo)."""
    y, t0, fs = _compressed_sum(record)
    idx = lambda r: int(round((2.0 * r / c - t0) * fs))
    peak = float(np.max(y[idx(target_range_m - 15.0): idx(target_range_m + 15.0)] ** 2))
    noise = float(np.mean(y[idx(noise_ranges_m[0]): idx(noise_ranges_m[1])] ** 2))
    return 10.0 * math.log10(max(peak - noise, 1e-300) / noise)


def rain_table(rates=(0.0, 25.0, 100.0), engine: str | None = None) -> dict:
    from gpusonar.config import load_scenario_config
    from gpusonar.sim.simulator import _noise_spectrum, run_scenario
    out = {"frequencies_hz": [2e3, 5e3, 8e3, 15e3, 30e3], "rows": []}
    band = np.linspace(4e3, 6e3, 201)
    target_range = math.dist((0.0, 0.0, 30.0), (0.0, 1100.0, 50.0))
    base = None
    for rate in rates:
        over = {"receiver": {"ambient_noise": {"rain_rate_mm_hr": rate}}}
        cfg = load_scenario_config(str(SCENES / "flank_rain_25mmh.yaml"), over)
        spec = _noise_spectrum(cfg["receiver"]["ambient_noise"])
        band_db = 10.0 * math.log10(float(np.mean(10.0 ** (spec(band) / 10.0))))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = run_scenario(str(SCENES / "flank_rain_25mmh.yaml"), overrides=over, engine=engine)
        snr = target_snr_db(res.records[0], target_range)
        row = {"rain_mm_hr": rate, "levels_db": [float(v) for v in spec(np.array(out["frequencies_hz"]))], "band_db": band_db, "snr_db": snr}
        if base is None:
            base = row
        row["noise_rise_db"] = band_db - base["band_db"]
        row["snr_drop_db"] = base["snr_db"] - snr
        out["rows"].append(row)
    return out


def seabed_table(rows=SEABED_ROWS, engine: str | None = None) -> dict:
    """Per row: 20 log10 |R| at the scene's two bottom-bounce grazing angles (projector at 31 m: lever arm 1 m below the
    array at 30 m; hydrophones at 30 m; target at 50 m, 48 m off, bed at 60 m) and the record's bottom-bottom echo minus
    its direct-direct echo (broadside beam, matched filter). Over the same geometry, bed-to-bed differences of the
    latter are those of 20 log10 (|R(g_tx)| |R(g_rx)|)."""
    from gpusonar.sim import bottom
    from gpusonar.sim.simulator import run_scenario
    tx, rx, tgt, depth = (0.0, 0.0, 31.0), (0.0, 0.0, 30.0), (0.0, 48.0, 50.0), 60.0
    img = (tgt[0], tgt[1], 2.0 * depth - tgt[2])
    g_tx, g_rx = (math.atan2(img[2] - p[2], math.hypot(tgt[1] - p[1], tgt[0] - p[0])) for p in (tx, rx))
    dd = math.dist(tx, tgt) + math.dist(rx, tgt)
    bb = math.dist(tx, img) + math.dist(rx, img)
    out = {"grazing_deg": (math.degrees(g_tx), math.degrees(g_rx)), "rows": []}
    for name in rows:
        par = bottom.sediment_reflection(name)
        r2 = float(np.prod(np.abs(bottom.reflection(np.array([g_tx, g_rx]), **par))))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = run_scenario(str(SCENES / "flank_bottom_chalk.yaml"), overrides={"environment": {"bottom": name}}, engine=engine)
        y, t0, fs = _compressed_sum(res.records[0])
        def at(path_m):
            i = int(round((path_m / 1500.0 - t0) * fs))
            return float(np.max(y[i - 30: i + 31]))
        out["rows"].append({"row": name, "R_db": 10.0 * math.log10(r2), "two_bounce_db": 20.0 * math.log10(r2),
                            "bottom_minus_direct_db": 20.0 * math.log10(at(bb) / at(dd))})
    return out


def sound_speed_table(depths=(0.0, 200.0, 700.0, 1000.0)) -> dict:
    from gpusonar import envbuild as eb
    out = {"depths_m": list(depths), "rows": []}
    zf = np.linspace(0.0, 1000.0, 2001)
    for eq in EQUATIONS:
        prof = eb.from_temperature_salinity(CAST["depth_m"], CAST["temperature_c"], CAST["salinity_psu"], eq, lat_deg=30.0)["profile"]
        c = np.interp(depths, prof["depth_m"], prof["speed_m_s"])
        cf = np.interp(zf, prof["depth_m"], prof["speed_m_s"])
        t = float(np.sum(0.5 * (1.0 / cf[1:] + 1.0 / cf[:-1]) * np.diff(zf)))
        out["rows"].append({"equation": eq, "speed_m_s": [float(v) for v in c], "travel_time_s": t})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=("cpp", "numpy"), default=None, help="simulator engine (default: sim/engine.py's)")
    args = ap.parse_args(argv)
    rain = rain_table(engine=args.engine)
    print("1. Rain noise (flank_rain_25mmh geometry, wind 5 m/s): spectrum level dB re 1 uPa^2/Hz")
    print("   rain mm/h " + "".join(f"{f / 1e3:>8.0f}k" for f in rain["frequencies_hz"]) + "   rise 4-6k   SNR    SNR drop")
    for row in rain["rows"]:
        print(f"   {row['rain_mm_hr']:>9.0f} " + "".join(f"{v:>9.1f}" for v in row["levels_db"])
              + f"   {row['noise_rise_db']:>8.2f}  {row['snr_db']:>6.1f}  {row['snr_drop_db']:>7.2f}")
    sea = seabed_table(engine=args.engine)
    print(f"\n2. Seabed rows (flank_bottom_chalk geometry, bottom bounces at {sea['grazing_deg'][0]:.2f} / {sea['grazing_deg'][1]:.2f} deg grazing)")
    print("   row                       loss per bounce dB   two bounces dB   record: bottom-bottom - direct dB")
    for row in sea["rows"]:
        print(f"   {row['row']:<25} {-row['R_db']:>12.2f}   {row['two_bounce_db']:>14.2f}   {row['bottom_minus_direct_db']:>14.2f}")
    ss = sound_speed_table()
    print("\n3. Sound speed of the example cast (m/s) and one-way vertical travel time 0-1000 m")
    print("   equation     " + "".join(f"{z:>9.0f} m" for z in ss["depths_m"]) + "   time ms   minus Chen-Millero us")
    t_cm = ss["rows"][0]["travel_time_s"]
    for row in ss["rows"]:
        print(f"   {row['equation']:<12} " + "".join(f"{v:>11.3f}" for v in row["speed_m_s"])
              + f"   {1e3 * row['travel_time_s']:.4f}   {1e6 * (row['travel_time_s'] - t_cm):>8.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
