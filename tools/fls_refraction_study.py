#!/usr/bin/env python3
"""FLS and SAS in a sound-speed gradient (sonar-xp9i, docs/tasks/FLS_REFRACTION.md): the studies behind the package.

    python3 tools/fls_refraction_study.py routes  [--json out.json]   # item 1: Bellhop tier vs the refracted provider
    python3 tools/fls_refraction_study.py measure [--json out.json]   # item 7: what today's chain loses (FLS, then SAS)
    python3 tools/fls_refraction_study.py all --json docs/tasks/fls_refraction_measurement.json   # both
    python3 tools/fls_refraction_study.py fls3d --json docs/tasks/fls_refraction_measurement.json
        # sonar-cto5: the elevation-measuring FLS (fls_330k_3d_thermocline) only, its key `fls3d` updated in the file
    python3 tools/fls_refraction_study.py narrow --json docs/tasks/fls_refraction_measurement.json
        # sonar-v3at: the Mills cross's narrow mode (fls_120k_cross_narrow_thermocline) only, its key `narrow`

Everything here is simulated at an illustrative profile (status `ours`): the numbers say how large the effects are on
the shipped sonars' geometry, not what any real water does. Needs GPUSONAR_BELLHOP for the Bellhop parts (they are
skipped and said so without it). One process, a few minutes on one CPU core (OMP_NUM_THREADS=1).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

# The illustrative thermocline of the scenes (configs/environments/thermocline_fls_ours.yaml): ours.
PROFILE_DEPTH = [0.0, 18.0, 25.0, 60.0]
PROFILE_SPEED = [1512.0, 1512.3, 1497.3, 1497.0]
WATER_DEPTH = 60.0
BOTTOM = {"speed": 1650.0, "density": 1.9, "attenuation": 0.8}   # illustrative fluid sand-like bed (ours)


def _bellhop():
    from gpusonar.sim.bellhop import find_bellhop
    return find_bellhop() if os.environ.get("GPUSONAR_BELLHOP") else None


def routes(out: dict) -> None:
    """Item 1: what the `eigenray` tier (Bellhop) costs and how well its grid serves an FLS window at 120 kHz, against
    the refracted provider; the fan-shooting ray code (python/gpusonar/raytrace.py) as a third route."""
    from gpusonar import raytrace
    from gpusonar.sim import refraction as rf
    from gpusonar.sim.bellhop import BellhopProvider, OceanEnvironment
    f = 120.0e3
    lam = 1500.0 / f
    zs = 24.0                                         # the scenes' sonar depth, in the thermocline's base
    rng = np.random.default_rng(7)
    pts = np.column_stack([rng.uniform(5.0, 300.0, 2000), rng.uniform(-150.0, 150.0, 2000), rng.uniform(0.5, 59.5, 2000)])
    prov = rf.RefractedProvider(1499.443, {"depth": PROFILE_DEPTH, "speed": PROFILE_SPEED}, bottom_z=WATER_DEPTH,
                                bottom=BOTTOM, max_order=1, engine="numpy")
    t0 = time.perf_counter()
    es = prov.eigenrays([0.0, 0.0, zs], pts)
    t_ref = time.perf_counter() - t0
    res = {"frequency_hz": f, "wavelength_m": lam, "source_depth_m": zs, "points": len(pts),
           "refracted": {"seconds_per_call_2000_points": round(t_ref, 3), "rays_found": int(es.valid.sum()),
                         "max_order": 1}}
    # the fan-shooting code: per pair
    prof = raytrace.Profile(PROFILE_DEPTH, PROFILE_SPEED, WATER_DEPTH)
    t0 = time.perf_counter()
    for p in pts[:10]:
        raytrace.eigenrays(prof, zs, p[2], float(np.hypot(p[0], p[1])), max_bounces=1, bottom=BOTTOM)
    res["fan_raytrace"] = {"seconds_per_pair": round((time.perf_counter() - t0) / 10.0, 3),
                           "seconds_for_2000_points": round(200.0 * (time.perf_counter() - t0), 1)}
    exe = _bellhop()
    if exe is None:
        res["bellhop"] = "not run: GPUSONAR_BELLHOP is not set"
        out["routes"] = res
        return
    env = OceanEnvironment(depth=WATER_DEPTH, ssp_depth=np.array(PROFILE_DEPTH), ssp_speed=np.array(PROFILE_SPEED),
                           bottom_speed=BOTTOM["speed"], bottom_density=BOTTOM["density"], bottom_attenuation=BOTTOM["attenuation"])
    rows = []
    direct = es.valid & (es.n_surface == 0) & (es.n_bottom == 0)
    for label, r_step, z_step in (("default grid (max_range/200, depth/50)", None, None), ("0.5 m grid", 0.5, 0.5),
                                  ("0.25 m grid", 0.25, 0.25)):
        bp = BellhopProvider(env, f, 330.0, range_step=r_step, depth_step=z_step, max_arrivals=8)
        t0 = time.perf_counter()
        bp.arrivals_for(zs)
        t_run = time.perf_counter() - t0
        t0 = time.perf_counter()
        eb = bp.eigenrays([0.0, 0.0, zs], pts)
        t_look = time.perf_counter() - t0
        # delay error of the first-order node-to-point correction: Bellhop's direct arrival against ours
        errs = []
        for i in range(len(pts)):
            ks = np.flatnonzero(direct[i])
            kb = np.flatnonzero(eb.valid[i] & (eb.n_surface[i] == 0) & (eb.n_bottom[i] == 0))
            if len(ks) and len(kb):
                errs.append(np.min(np.abs(eb.delay[i, kb][:, None] - es.delay[i, ks][None, :])))
        errs = np.asarray(errs) * 1500.0 / lam
        n_nodes = len(bp.ranges) * len(bp.depths)
        rows.append({"grid": label, "range_step_m": float(bp.ranges[1] - bp.ranges[0]), "depth_step_m": float(bp.depths[1] - bp.depths[0]),
                     "receivers": n_nodes, "bellhop_seconds_per_source_depth": round(t_run, 1), "lookup_seconds": round(t_look, 2),
                     "direct_delay_error_wavelengths_median": round(float(np.median(errs)), 3),
                     "direct_delay_error_wavelengths_p95": round(float(np.percentile(errs, 95)), 3),
                     "direct_delay_error_wavelengths_max": round(float(errs.max()), 3), "points_compared": int(len(errs))})
    # ours against Bellhop at grid nodes exactly (no node-to-point correction): the oracle comparison
    bp = BellhopProvider(env, f, 330.0, range_step=10.0, depth_step=5.0, max_arrivals=8)
    arr = bp.arrivals_for(zs)
    node_err, amp_db = [], []
    for iz, z in enumerate(bp.depths):
        for ir, r in enumerate(bp.ranges):
            if r < 20.0:
                continue
            sol = rf.solve(prov.profile, zs, np.array([z]), np.array([r]), 1)
            if sol is None:
                continue
            for k in range(len(sol["t"])):
                ns, nb = sol["n_surface"][k], sol["n_bottom"][k]
                same = np.flatnonzero((arr.n_surface[iz][ir] == ns) & (arr.n_bottom[iz][ir] == nb))
                if not len(same):
                    continue
                j = same[np.argmin(np.abs(arr.delay[iz][ir][same] - sol["t"][k]))]
                node_err.append(abs(arr.delay[iz][ir][j] - sol["t"][k]))
                if ns == 0 and nb == 0 and not sol["caustic"][k]:
                    amp_db.append(20.0 * np.log10(abs(arr.amplitude[iz][ir][j]) / sol["amplitude"][k]))
    node_err = np.asarray(node_err) * 1500.0 / lam
    res["bellhop"] = {"program": os.path.basename(exe), "grids": rows,
                      "at_nodes": {"arrivals_matched": int(len(node_err)),
                                   "delay_difference_wavelengths_median": round(float(np.median(node_err)), 4),
                                   "delay_difference_wavelengths_max": round(float(node_err.max()), 4),
                                   "direct_amplitude_db_median": round(float(np.median(amp_db)), 2),
                                   "direct_amplitude_db_p95_abs": round(float(np.percentile(np.abs(amp_db), 95)), 2)}}
    out["routes"] = res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("routes", "measure", "fls3d", "narrow", "all"))
    ap.add_argument("--json", help="write the results here")
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    out: dict = {"status": "ours: simulated, illustrative profile", "profile": {"depth_m": PROFILE_DEPTH, "speed_m_s": PROFILE_SPEED}}
    if args.what in ("fls3d", "narrow") and args.json and os.path.exists(args.json):
        with open(args.json, encoding="utf-8") as fh:   # update the elevation-measuring FLS's part, keep the rest
            out = json.load(fh)
    if args.what == "fls3d":
        from fls_refraction_measure import measure_fls3d   # noqa: E402 (tools/ beside this file)
        measure_fls3d(out)
    if args.what == "narrow":
        from fls_refraction_measure import measure_narrow   # noqa: E402 (tools/ beside this file)
        measure_narrow(out)
    if args.what in ("routes", "all"):
        routes(out)
    if args.what in ("measure", "all"):
        from fls_refraction_measure import measure      # noqa: E402 (tools/ beside this file)
        measure(out)
    text = json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    print(text)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
