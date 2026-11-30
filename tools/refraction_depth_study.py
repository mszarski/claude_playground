#!/usr/bin/env python3
"""Depth through the profile the vehicle holds: what each rung of the sound-speed ladder buys the two depth estimators
once both trace their rays through it (libs/live raytrace.hpp), and what the profile ensemble adds where the single
tilt's sigma was too small.

  Waters   the stage-2 study's four illustrative profiles (200 m of water, vehicle at 50 m, targets at 20 and 120 m) and the
           deep one (1000 m, vehicle at 225 m, targets at 40 and 150 m). DEFINED BY PARAMETERS; not data from any place.
  Truth    an independent ray integration through the true profile (midpoint rule in range, 1 m steps, mirrored at the
           boundaries, surface and bottom reflections counted apart; nothing shared with the chain's ray code): the
           earliest path that touches no boundary and the earliest once-surface-reflected path, at 1, 3, 6 and 12 km.
  Measured taken as exact, so that what is left is the profile alone:
             multipath  the two-way delay of the echo reflected at the surface both ways behind the direct one, and the
                        direct echo's two-way time (what one row measures)
             elevation  the first arrival's angle and its travel time (what stacked rows measure)
  Rungs    prior / local (nothing but the sound speed at the vehicle), family: isothermal assumed, built from 10 m about the
           vehicle's depth, built from a dive through the column, supplied: the true profile
  For each the depth the estimator gives through that rung's profile, the sigma it reports (the rung's claim as one tilt
  about the vehicle, through the rays), whether truth is within two sigma, and, with the ensemble
  (elevation.profile.ensemble: the unsampled water continued with each of GRADIENTS for EXTENT m), whether truth is within
  the ensemble's span. Where the true water has no direct or no surface path the case is counted as such; where the rung's
  profile has none the estimator says so and gives no depth.
  Fusion   multipath and elevation combined as the chain does (libs/live multipath_fuse), their profile errors taken as one.
  Bellhop  (--bellhop, needs GPUSONAR_BELLHOP) simulated pings through the deep profile: the estimator itself on one row.

Writes docs/design/refraction_depth_study.json.
Usage: tools/refraction_depth_study.py [--bellhop] [--no-write]
"""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import gpusonar as gs  # noqa: E402
from gpusonar import multipath_depth as mp  # noqa: E402

core = gs.core
OUT = ROOT / "docs" / "design" / "refraction_depth_study.json"
RANGES = (1000.0, 3000.0, 6000.0, 12000.0)
PRESSURE = 0.017
GRADIENT_SIGMA = 0.05                 # the prior the deployment files ship (unconfirmed)
SENSOR_SIGMA = 0.1                    # m/s, illustrative
GRADIENTS = [-0.15, -0.05, PRESSURE]  # the ensemble's: what the unsampled water is thought able to hold here (illustrative)
EXTENT = [25.0, 50.0, 100.0]          # m: how far such a gradient may run beyond the sampled water (illustrative)
FC, BAND = 5000.0, 2000.0


def family(p, bottom):
    d, c = core.live_family_profile(p, 0.0, 1500.0, bottom)
    return np.array(d), np.array(c)


ISO = {"family": "isothermal", "family_gradient": PRESSURE}
STRONG = {"family": "mixed_layer", "family_gradient": PRESSURE, "layer_depth": 30.0, "thermocline_gradient": -0.15, "thermocline_thickness": 40.0}
WATERS = [("isothermal", ISO, 200.0, 50.0, (20.0, 120.0)),
          ("mixed layer 30 m over a strong thermocline (-0.15 /s for 40 m)", STRONG, 200.0, 50.0, (20.0, 120.0)),
          ("mixed layer 50 m over a weak thermocline (-0.05 /s for 60 m)",
           {"family": "mixed_layer", "family_gradient": PRESSURE, "layer_depth": 50.0, "thermocline_gradient": -0.05, "thermocline_thickness": 60.0}, 200.0, 50.0, (20.0, 120.0)),
          ("no mixed layer: -0.05 /s from the surface to 100 m",
           {"family": "mixed_layer", "family_gradient": PRESSURE, "layer_depth": 1.0, "thermocline_gradient": -0.05, "thermocline_thickness": 99.0}, 200.0, 50.0, (20.0, 120.0)),
          ("deep water: mixed layer 30 m, strong thermocline, pressure gradient to 1000 m", STRONG, 1000.0, 225.0, (40.0, 150.0))]


def shoot(depth, speed, z0, angles, ranges, water, dr=1.0):
    """Rays from depth z0 at elevation `angles` (rad, UP positive): {range: (depth, time, surface bounces, bottom bounces)}.
    Midpoint rule in range. Independent of the chain's ray code."""
    grad = np.diff(speed) / np.diff(depth)
    c_of = lambda z: np.interp(z, depth, speed)                                         # noqa: E731
    g_of = lambda z: grad[np.clip(np.searchsorted(depth, z, side="right") - 1, 0, len(grad) - 1)]   # noqa: E731
    z, th, t = np.full(len(angles), float(z0)), np.array(angles, dtype=float), np.zeros(len(angles))
    ns, nb = np.zeros(len(angles), dtype=int), np.zeros(len(angles), dtype=int)
    out, marks = {}, sorted(ranges)
    for i in range(int(round(max(ranges) / dr))):
        zm = np.clip(z - 0.5 * dr * np.tan(th), 0.0, water)
        thm = th + 0.5 * dr * g_of(z) / c_of(z)
        z = z - dr * np.tan(thm)
        th = th + dr * g_of(zm) / c_of(zm)
        t = t + dr / (c_of(zm) * np.cos(thm))
        up, down = z < 0.0, z > water
        z[up], th[up] = -z[up], -th[up]
        z[down], th[down] = 2.0 * water - z[down], -th[down]
        ns += up
        nb += down
        while marks and (i + 1) * dr >= marks[0] - 1e-9:
            out[marks.pop(0)] = (z.copy(), t.copy(), ns.copy(), nb.copy())
    return out


def true_paths(depth, speed, z_own, z_target, water):
    """{range: {"direct": (time, elevation) or None, "surface": (time, elevation) or None}}: the earliest path of each kind,
    by the independent integration (a coarse fan, then a dense one between the neighbours that straddle the target)."""
    angles = np.radians(np.linspace(-25.0, 25.0, 20001))
    fan = shoot(depth, speed, z_own, angles, RANGES, water)
    out = {}
    for r in RANGES:
        z, t, ns, nb = fan[r]
        miss = z - z_target
        got = {}
        for kind, want in (("direct", 0), ("surface", 1)):
            ok = (ns[:-1] == want) & (ns[1:] == want) & (nb[:-1] == 0) & (nb[1:] == 0)
            pairs = np.nonzero((miss[:-1] * miss[1:] <= 0.0) & ok & (np.abs(z[1:] - z[:-1]) < 20.0))[0]
            best = None
            for i in sorted(pairs, key=lambda q: t[q])[:4]:
                fine = np.linspace(angles[i], angles[i + 1], 801)
                zf, tf, nsf, nbf = shoot(depth, speed, z_own, fine, (r,), water)[r]
                keep = (nsf == want) & (nbf == 0)
                if not keep.any():
                    continue
                k = np.flatnonzero(keep)[np.argmin(np.abs(zf[keep] - z_target))]
                if abs(zf[k] - z_target) < 0.2:
                    # the time at the target's depth itself: along the wavefront dt/dz = -sin(elevation) / c (z down, elevation up)
                    best = (float(tf[k]), float(fine[k]))
                    break
            got[kind] = best
        out[r] = got
    return out


def rungs_of(depth, speed, z_own, water):
    """{label: the water profile each rung hands the rays (core.live_water_profile), with the ensemble's members}."""
    c_own = float(np.interp(z_own, depth, speed))
    ens = {"ensemble": True, "ensemble_gradients": GRADIENTS, "ensemble_extents": EXTENT}

    def ladder(options, samples=(), supplied=((), ())):
        o = dict({"sample_sigma": SENSOR_SIGMA, "age_sigma_per_hour": 0.0, "distance_sigma_per_km": 0.0}, **options, **ens)
        lad = core.SoundSpeedLadder(o)
        for z in samples:
            lad.add(0, 0.0, 0.0, float(z), float(np.interp(z, depth, speed)))
        got = lad.evaluate(0, 0.0, 0.0, z_own, c_own, True, water, list(supplied[0]), list(supplied[1]), 0.0, GRADIENT_SIGMA)
        return core.live_water_profile(o, got, [], [], False, 0.0, GRADIENT_SIGMA, z_own, c_own, water)

    return {"prior / local: nothing but the sound speed at the vehicle": ladder({"ladder": ["local"]}),
            "family: isothermal (assumed)": ladder({"ladder": ["family"], "family": "isothermal", "family_gradient": PRESSURE}),
            "built: sampled 10 m about its own depth": ladder({"ladder": ["built"]}, np.arange(z_own - 5.0, z_own + 5.01, 1.0)),
            "built: dived through the whole column": ladder({"ladder": ["built"]}, np.arange(1.0, min(water, 500.0), 1.0)),
            "supplied: the true profile": ladder({"ladder": ["supplied"], "supplied_sigma": SENSOR_SIGMA}, supplied=(depth, speed))}


def multipath_through(water_profile, z_own, slant, tau, water):
    """The depth whose both-ways surface delay through `water_profile` is `tau`, with the sigma and the ensemble's
    depths: (depth, sigma, [ensemble], reason). The estimator's own mapping (libs/live multipath_rays.cpp), noise-free."""
    g = {"range_m": slant, "array_depth": z_own, "projector_depth": z_own, "sound_speed": float(np.interp(z_own, water_profile["depth"], water_profile["speed"])),
         "f_centre": FC, "bandwidth": BAND, "water_depth": water, "profile": water_profile}
    o = dict(mp.cpp_options({"gradient_sigma_per_s": GRADIENT_SIGMA, "max_depth_m": min(water, 500.0)}), rays=1)
    grid = np.linspace(0.5, min(water, 500.0) - 0.5, 1200)
    info = core.live_multipath_rays(g, o, [float(z) for z in grid])
    paths = np.array([i["paths"] for i in info])
    if not (paths & 1).any():
        return None, None, [], "no_direct_path"
    if not (paths == 3).any():
        return None, None, [], "no_surface_path"
    d = np.array([i["surface_delay"] for i in info])
    ok = np.isfinite(d)
    cross = np.flatnonzero(ok[:-1] & ok[1:] & ((d[:-1] - tau) * (d[1:] - tau) <= 0.0))
    if cross.size == 0:
        return None, None, [], "no_such_delay"
    k = int(cross[0])
    z = float(grid[k] + (grid[k + 1] - grid[k]) * (tau - d[k]) / (d[k + 1] - d[k]))
    one = core.live_multipath_rays(g, o, [z])[0]
    if one["paths"] != 3:
        return z, float("inf"), [], ""
    return z, float(one["sigma"]), [float(v) for v in one["ensemble"]], ""


def study():
    R = {"note": "illustrative profiles defined by parameters in tools/refraction_depth_study.py; not data", "ranges_m": list(RANGES),
         "gradient_sigma_per_s": GRADIENT_SIGMA, "sensor_sigma_m_s": SENSOR_SIGMA, "ensemble": {"gradients_per_s": GRADIENTS, "extent_m": EXTENT}, "cases": []}
    for name, p, water, z_own, targets in WATERS:
        depth, speed = family(p, water + 100.0)
        c_own = float(np.interp(z_own, depth, speed))
        rungs = rungs_of(depth, speed, z_own, water)
        for z_t in targets:
            truth = true_paths(depth, speed, z_own, z_t, water)
            for r in RANGES:
                d_, s_ = truth[r]["direct"], truth[r]["surface"]
                case = {"water": name, "vehicle_depth_m": z_own, "target_depth_m": z_t, "range_m": r, "direct_path": d_ is not None, "surface_path": s_ is not None,
                        "rungs": {}}
                for label, w in rungs.items():
                    e = {}
                    if d_ is not None:
                        # stacked rows: the first arrival's angle and time
                        slant, angle = c_own * d_[0], d_[1]
                        z = core.ray_depth_arcs(z_own, angle, slant, w["depth"], w["speed"], water)
                        sig = core.live_profile_depth_sigma(z_own, angle, slant, w["depth"], w["speed"], w["sigma"] or [1e9] * len(w["depth"]), GRADIENT_SIGMA, water, True)
                        zs = [z] + [core.ray_depth_arcs(z_own, angle, slant, w["depth"], m, water) for m in w["ensemble"]]
                        e["elevation"] = {"depth_m": z, "error_m": z - z_t, "sigma_m": sig, "ensemble_m": [min(zs), max(zs)]}
                    if d_ is not None and s_ is not None:
                        slant, tau = c_own * d_[0], 2.0 * (s_[0] - d_[0])
                        z, sig, ens, reason = multipath_through(w, z_own, slant, tau, water)
                        if z is None:
                            e["multipath"] = {"depth_m": None, "reason": reason}
                        else:
                            zs = [z] + [v for v in ens if np.isfinite(v)]
                            e["multipath"] = {"depth_m": z, "error_m": z - z_t, "sigma_m": sig, "ensemble_m": [min(zs), max(zs)],
                                              "ensemble_complete": bool(all(np.isfinite(v) for v in ens))}
                        if z is not None and np.isfinite(sig) and "elevation" in e and sig > 0.0 and e["elevation"]["sigma_m"] > 0.0:
                            # the chain's fusion: here both sigmas are the profile's, one error in both
                            f = core.live_multipath_fuse(z, sig, e["elevation"]["depth_m"], e["elevation"]["sigma_m"], [], 3.0, sig, e["elevation"]["sigma_m"])
                            e["fused"] = {"depth_m": f["depth"], "error_m": f["depth"] - z_t, "sigma_m": f["sigma"], "consistent": bool(f["consistent"])}
                    case["rungs"][label] = e
                R["cases"].append(case)
    R["summary"] = summarise(R["cases"])
    R["stage2_rerun"] = stage2_rerun()
    return R


def stage2_rerun():
    """The stage-2 ladder study again (tools/popoto_stage2_study.py: its profiles, cases and independent first arrivals,
    bounces included), the depth now by the arcs, with what the ensemble adds: per rung and range, how often truth is
    within two sigma of the single tilt and how often within the ensemble's span."""
    sys.path.insert(0, str(ROOT / "tools"))
    import popoto_stage2_study as S2
    rows = {}
    for name, p in S2.PROFILES.items():
        depth, speed = S2.true_profile(p)
        for z_own, z_target in S2.CASES:
            arrivals = S2.first_arrivals(depth, speed, z_own, z_target, S2.RANGES, S2.WATER)
            c_own = float(np.interp(z_own, depth, speed))
            rungs = rungs_of(depth, speed, z_own, S2.WATER)
            for r in S2.RANGES:
                if arrivals[r] is None:
                    continue
                t, angle, bounces = arrivals[r]
                slant = c_own * t
                for label, w in rungs.items():
                    z = core.ray_depth_arcs(z_own, angle, slant, w["depth"], w["speed"], S2.WATER)
                    sig = core.live_profile_depth_sigma(z_own, angle, slant, w["depth"], w["speed"], w["sigma"] or [1e9] * len(w["depth"]), GRADIENT_SIGMA, S2.WATER, True)
                    zs = [z] + [core.ray_depth_arcs(z_own, angle, slant, w["depth"], m, S2.WATER) for m in w["ensemble"]]
                    e = rows.setdefault(label, {}).setdefault(str(int(r)), {"cases": 0, "within_two_sigma": 0, "within_ensemble": 0, "within_either": 0, "errors_m": [],
                                                                            "sigmas_m": [], "spans_m": []})
                    in_sigma, in_span = abs(z - z_target) <= 2.0 * sig + 0.5, min(zs) - 0.5 <= z_target <= max(zs) + 0.5
                    e["cases"] += 1
                    e["within_two_sigma"] += int(in_sigma)
                    e["within_ensemble"] += int(in_span)
                    e["within_either"] += int(in_sigma or in_span)
                    e["errors_m"].append(float(z - z_target))
                    e["sigmas_m"].append(float(sig))
                    e["spans_m"].append([float(min(zs)), float(max(zs))])
    return rows


def summarise(cases):
    """By estimator, rung and range, over every water and target: how wrong, what sigma, how often truth is inside
    two sigma and inside the ensemble's span."""
    out = {}
    labels = list(cases[0]["rungs"])
    for est in ("multipath", "elevation", "fused"):
        out[est] = {}
        for label in labels:
            row = {}
            for r in RANGES:
                items = [c["rungs"][label].get(est) for c in cases if c["range_m"] == r]
                with_path = [i for i in items if i is not None]
                given = [i for i in with_path if i.get("depth_m") is not None]
                err = np.array([abs(i["error_m"]) for i in given])
                entry = {"cases_with_the_paths": len(with_path), "depth_given": len(given), "said_no_path": len(with_path) - len(given)}
                if given:
                    sig = np.array([i["sigma_m"] for i in given])
                    entry.update(median_abs_error_m=float(np.median(err)), worst_abs_error_m=float(err.max()), median_sigma_m=float(np.median(sig)),
                                 within_two_sigma=int(np.sum(err <= 2.0 * sig + 0.5)))
                    if est != "fused":
                        entry["within_ensemble"] = int(sum(i["ensemble_m"][0] - 0.5 <= i["depth_m"] - i["error_m"] <= i["ensemble_m"][1] + 0.5 for i in given))
                row[str(int(r))] = entry
            out[est][label] = row
    out["true_water"] = {str(int(r)): {"cases": sum(c["range_m"] == r for c in cases), "direct_path": sum(c["range_m"] == r and c["direct_path"] for c in cases),
                                        "direct_and_surface": sum(c["range_m"] == r and c["direct_path"] and c["surface_path"] for c in cases)} for r in RANGES}
    return out


def bellhop_pings():
    """The estimator itself on Bellhop-simulated pings of the one-row face sonar through the deep profile: vehicle at 225 m,
    targets at 150 and 40 m, with each rung's profile."""
    sys.path.insert(0, str(ROOT / "tests" / "python"))
    import test_multipath_depth as T
    depth, speed = [0.0, 30.0, 70.0, 1000.0], [1500.0, 1500.5, 1494.5, 1510.3]
    own, water = 225.0, 1000.0
    rungs = rungs_of(np.array(depth), np.array(speed), own, water)
    rows = []
    for target in (150.0, 40.0):
        for rng, ts in ((1000.0, -10.0), (3000.0, 5.0), (6000.0, 18.0), (12000.0, 30.0)):
            cfg = T.scenario(own, target, rng, ts=ts)
            cfg["fidelity"] = "eigenray"
            cfg["propagation"] = {"environment": {"depth": water, "ssp_depth": depth, "ssp_speed": speed, "bottom_speed": 1480.0, "bottom_density": 1.2, "bottom_attenuation": 1.0},
                                  "frequency": FC, "max_range": rng + 1000.0, "range_step": 50.0, "depth_step": 5.0, "max_arrivals": 8}
            rec, origin = T.prepared(cfg)
            slant = float(np.hypot(rng, target - own)) + 1.0
            row = {"target_depth_m": target, "range_m": rng, "rungs": {}}
            flat = core.live_multipath_detection(rec, tuple(origin), 0.0, slant, mp.cpp_options({"gradient_sigma_per_s": GRADIENT_SIGMA, "water_depth": water}))
            row["rungs"]["flat boundaries, no profile (as before)"] = {"depth_m": flat["depth"] if flat["valid"] else None, "sigma_m": flat["sigma"] if flat["valid"] else None,
                                                                    "reason": flat["reason"]}
            for label, w in rungs.items():
                t0 = time.perf_counter()
                d = core.live_multipath_detection(rec, tuple(origin), 0.0, slant, dict(mp.cpp_options({"gradient_sigma_per_s": GRADIENT_SIGMA, "water_depth": water}), rays=1), profile=w)
                e = {"depth_m": d["depth"] if d["valid"] else None, "sigma_m": d["sigma"] if d["valid"] else None, "reason": d["reason"], "seconds": time.perf_counter() - t0}
                if d["valid"]:
                    zs = [d["depth"]] + [v for v in d["ensemble"] if np.isfinite(v)]
                    e.update(error_m=d["depth"] - target, ensemble_m=[min(zs), max(zs)])
                row["rungs"][label] = e
            rows.append(row)
    return rows


def q72_perturbed_profiles():
    """Pre-mission reference profile (`slope_1000m_silt_profile`, 1000 m water) and four realistic true-ocean departures."""
    ref_d = np.array([0.0, 50.0, 200.0, 250.0, 600.0, 1000.0], dtype=float)
    base_d = np.array([0.0, 50.0, 200.0, 600.0, 1000.0], dtype=float)
    base_c = np.array([1510.0, 1509.0, 1492.0, 1486.0, 1492.0], dtype=float)
    ref_c = np.interp(ref_d, base_d, base_c)
    ref_sigma = np.array([2.0, 2.5, 2.5, 0.4, 0.4, 0.4], dtype=float)
    z_fine = np.unique(np.concatenate([np.arange(0.0, 260.0, 5.0), np.arange(260.0, 1001.0, 20.0), [1000.0]]))
    c_base = np.interp(z_fine, ref_d, ref_c)
    # 1) +3.0 m/s surface seasonal/diurnal warming decaying over upper 80 m.
    c_warm = c_base + 3.0 * np.exp(-z_fine / 80.0)
    # 2) +15 m deeper mixed layer and 25% steeper thermocline gradient.
    d_plus = np.array([0.0, 65.0, 215.0, 600.0, 1000.0])
    g_th = (1492.0 - 1509.0) / 150.0
    c_plus_k = np.array([1511.2, 1510.2, 1510.2 + 1.25 * g_th * 150.0, 1486.0, 1492.0])
    c_shift_plus = np.interp(z_fine, d_plus, c_plus_k)
    # 3) -15 m shallower mixed layer and 25% weaker thermocline gradient.
    d_minus = np.array([0.0, 35.0, 185.0, 600.0, 1000.0])
    c_minus_k = np.array([1508.5, 1507.8, 1507.8 + 0.75 * g_th * 150.0, 1486.0, 1492.0])
    c_shift_minus = np.interp(z_fine, d_minus, c_minus_k)
    # 4) Mode-1 baroclinic eddy / internal-tide anomaly + surface offset.
    c_mode1 = c_base + 2.2 * np.cos(np.pi * z_fine / 180.0) * np.exp(-z_fine / 200.0)
    waters = [
        ("surface_warming_3m_s", z_fine, c_warm),
        ("thermocline_deeper_15m_steeper_25pct", z_fine, c_shift_plus),
        ("thermocline_shallower_15m_weaker_25pct", z_fine, c_shift_minus),
        ("baroclinic_mode1_anomaly", z_fine, c_mode1),
    ]
    return ref_d, ref_c, ref_sigma, waters


def q72_bellhop_chain():
    """Multi-range Bellhop `eigenray` 96-channel waveform check on `popoto_long_range_3row` (`popoto_face_3x32`) in
    `slope_1000m_silt_profile` with +3 m/s surface warming in the true ocean vs the unperturbed reference SSP in the chain,
    comparing Arm 0, Arm 1 and Arm 2 across BOTH Python and C++ LiveChain engines."""
    from gpusonar import elevation as elev
    from gpusonar import live
    from gpusonar.live import LiveChain
    from gpusonar.sim import run_scenario

    ref_d, ref_c, ref_sigma, waters = q72_perturbed_profiles()
    z_true_prof, c_true_prof = waters[0][1], waters[0][2]  # +3.0 m/s surface warming
    z_sub = z_true_prof[::2]
    c_sub = c_true_prof[::2]
    if z_sub[-1] != 1000.0:
        z_sub = np.append(z_sub, 1000.0)
        c_sub = np.append(c_sub, c_true_prof[-1])
    own_z, water = 50.0, 1000.0
    c_own = float(np.interp(own_z, z_true_prof, c_true_prof))
    arms = {
        "arm0_gradient_prior": {"gradient_per_s": PRESSURE, "gradient_sigma_per_s": GRADIENT_SIGMA,
                                "water_depth": water, "sector_from_rays": {}, "multipath_sigma": {}},
        "arm1_unanchored_supplied": {"ssp": {"depth": ref_d.tolist(), "speed": ref_c.tolist()},
                                     "gradient_per_s": None, "gradient_sigma_per_s": GRADIENT_SIGMA,
                                     "water_depth": water, "sector_from_rays": {}, "multipath_sigma": {},
                                     "profile": {"supplied": {"sigma_m_s": 2.5}}},
        "arm2_anchored_supplied_ens": {"ssp": {"depth": ref_d.tolist(), "speed": ref_c.tolist()},
                                       "gradient_per_s": None, "gradient_sigma_per_s": GRADIENT_SIGMA,
                                       "water_depth": water, "sector_from_rays": {}, "multipath_sigma": {},
                                       "profile": {"supplied": {"sigma_profile_m_s": ref_sigma.tolist(),
                                                                "anchor_local": True, "anchor_decay_m": 75.0,
                                                                "sample_sigma_m_s": 0.1},
                                                   "ensemble": {"gradients_per_s": [-0.18, -0.08, PRESSURE],
                                                                "extent_m": [40.0, 80.0], "sigma_members": True}}},
    }
    out = []
    for rng, z_target, ts in ((2000.0, 60.0, 15.0), (5000.0, 150.0, 20.0), (8000.0, 150.0, 25.0)):
        sc = {
            "name": f"q72_bellhop_{int(rng)}",
            "sonar": "popoto_long_range_3row",
            "fidelity": "eigenray",
            "sonar_overrides": {"receive": {"kind": "baseband", "sample_rate": 8.0e3,
                                            "window": {"range": [max(1000.0, rng - 700.0), rng + 700.0]}},
                                "transmit": {"waveform": {"duration": 1.0}}},
            "environment": {"sound_speed": c_own, "water_depth": water},
            "propagation": {"environment": {"depth": water, "ssp_depth": z_sub.tolist(), "ssp_speed": c_sub.tolist(),
                                            "bottom_speed": 1575.0, "bottom_density": 1.7, "bottom_attenuation": 1.0},
                            "frequency": FC, "max_range": rng + 800.0, "range_step": 50.0, "depth_step": 10.0, "max_arrivals": 12},
            "platform": {"position": [0.0, 0.0, own_z], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
            "pings": {"count": 1, "interval": 18.0},
            "scene": [{"type": "points", "label": "target", "positions": [[0.0, rng, z_target]], "target_strength_db": ts + 10.0}],
            "absorption": "ainslie_mccolm",
            "receiver": {"adc": False, "noise_rms": 1.0e-8},
            "seed": 72,
        }
        rec = run_scenario(sc).records[0]
        live.apply_nav_facts(rec, {"sound_speed_measured": 1})
        row_out = {"range_m": rng, "own_depth_m": own_z, "target_depth_m": z_target, "c_own_true_m_s": c_own,
                   "c_own_ref_m_s": float(np.interp(own_z, ref_d, ref_c)), "arms": {}}
        for arm_name, el_cfg in arms.items():
            per_eng = {}
            for eng in ("python", "cpp"):
                with LiveChain({"bearings_deg": [-20.0, 20.0, 0.5], "cfar": {"pfa": 1e-6, "guard_m": 20.0, "train_m": 120.0},
                                "backend": "host", "engine": eng, "elevation": el_cfg}) as ch:
                    rep = ch.process(rec.copy())
                det = max(rep["detections"], key=lambda d: d["snr_db"])
                per_eng[eng] = det
            py_d, cpp_d = per_eng["python"], per_eng["cpp"]
            row_out["arms"][arm_name] = {
                "range_m_reported": cpp_d["range_m"],
                "depth_m_cpp": cpp_d["depth_m"],
                "depth_m_py": py_d["depth_m"],
                "py_cpp_depth_diff_m": abs(py_d["depth_m"] - cpp_d["depth_m"]),
                "error_m": cpp_d["depth_m"] - z_target,
                "depth_refraction_sigma_m": cpp_d["depth_refraction_sigma_m"],
                "depth_sigma_m": cpp_d["depth_sigma_m"],
                "py_cpp_sigma_diff_m": abs(py_d["depth_sigma_m"] - cpp_d["depth_sigma_m"]),
                "depth_ensemble_m": cpp_d.get("depth_ensemble_m"),
                "profile_source": cpp_d.get("depth_profile_source", "gradient_prior"),
            }
        out.append(row_out)
    return out


def q72_study(bellhop=False):
    """Q72 before->after evaluation for `popoto_face_3x32` across `[1.7, 2.0, 3.0, 5.0, 8.0, 12.0] km` and
    `z_true in [4, 30, 60, 150, 300] m` under four perturbed ocean states vs a pre-mission ocean model."""
    from gpusonar import buildspec as bs
    from gpusonar import elevation as elev

    spec = bs.load("popoto_face_3x32")
    derived = bs.derive(spec)
    perf = bs.performance(derived, ranges=(1700.0, 2000.0, 3000.0, 5000.0, 8000.0, 12000.0))
    heights = np.repeat(derived["heights_m"], derived["per_row"][0])
    roll_rad = np.radians(0.2)
    q72_ranges = (1700.0, 2000.0, 3000.0, 5000.0, 8000.0, 12000.0)
    z_targets = (4.0, 30.0, 60.0, 150.0, 300.0)
    own_depths = (50.0, 225.0)
    water = 1000.0
    ref_d, ref_c, ref_sigma, waters = q72_perturbed_profiles()

    ens_cfg = {"ensemble": True, "ensemble_gradients": [-0.18, -0.08, PRESSURE], "ensemble_extents": [40.0, 80.0],
               "ensemble_sigma_members": True}
    po_arm1 = elev.profile_options({"supplied": {"sigma_m_s": 2.5}})
    po_arm2 = elev.profile_options({"supplied": {"sigma_profile_m_s": ref_sigma.tolist(), "anchor_local": True,
                                                 "anchor_decay_m": 75.0, "sample_sigma_m_s": 0.1}})
    po_arm2_ens = elev.profile_options({"supplied": {"sigma_profile_m_s": ref_sigma.tolist(), "anchor_local": True,
                                                     "anchor_decay_m": 75.0, "sample_sigma_m_s": 0.1},
                                        "ensemble": {"gradients_per_s": [-0.18, -0.08, PRESSURE],
                                                     "extent_m": [40.0, 80.0], "sigma_members": True}})

    angles_coarse = np.radians(np.linspace(-25.0, 25.0, 4001))

    def first_paths_from_fan(depth, speed, z_own, fan, z_target):
        res = {}
        for r in q72_ranges:
            z, t, ns, nb = fan[r]
            miss = z - z_target
            same_bounces = (ns[:-1] == ns[1:]) & (nb[:-1] == nb[1:])
            pairs = np.nonzero((miss[:-1] * miss[1:] <= 0.0) & same_bounces & (np.abs(z[1:] - z[:-1]) < 25.0))[0]
            best = None
            for idx in sorted(pairs, key=lambda q: t[q])[:4]:
                fine = np.linspace(angles_coarse[idx], angles_coarse[idx + 1], 101)
                zf, tf, nsf, nbf = shoot(depth, speed, z_own, fine, (r,), water)[r]
                keep = (nsf == ns[idx]) & (nbf == nb[idx])
                if not keep.any():
                    continue
                k = np.flatnonzero(keep)[np.argmin(np.abs(zf[keep] - z_target))]
                if abs(zf[k] - z_target) < 0.25:
                    best = (float(tf[k]), float(fine[k]), int(nsf[k] + nbf[k]))
                    break
            res[r] = best
        return res

    cases = []
    for w_name, z_true, c_true in waters:
        for z_own in own_depths:
            c_own = float(np.interp(z_own, z_true, c_true))
            fan = shoot(z_true, c_true, z_own, angles_coarse, q72_ranges, water)
            d0, c0 = elev.gradient_profile(z_own, c_own, PRESSURE, water)
            lad1 = core.SoundSpeedLadder(po_arm1).evaluate(0, 0.0, 0.0, z_own, c_own, True, water,
                                                           ref_d.tolist(), ref_c.tolist(), 0.0, GRADIENT_SIGMA)
            lad2 = core.SoundSpeedLadder(po_arm2).evaluate(0, 0.0, 0.0, z_own, c_own, True, water,
                                                           ref_d.tolist(), ref_c.tolist(), 0.0, GRADIENT_SIGMA)
            lad2e = core.SoundSpeedLadder(po_arm2_ens).evaluate(0, 0.0, 0.0, z_own, c_own, True, water,
                                                                ref_d.tolist(), ref_c.tolist(), 0.0, GRADIENT_SIGMA)
            wp2e = core.live_water_profile(po_arm2_ens, lad2e, ref_d.tolist(), ref_c.tolist(), False, 0.0,
                                           GRADIENT_SIGMA, z_own, c_own, water)
            for z_t in z_targets:
                paths = first_paths_from_fan(z_true, c_true, z_own, fan, z_t)
                for r in q72_ranges:
                    p_ = paths[r]
                    if p_ is None:
                        continue
                    t_arr, angle, n_surf = p_
                    slant = c_own * t_arr
                    row_snr = perf["row_snr_db"]["ship"][str(float(r))]
                    sig_ang = float(elev.sin_elevation_sigma(heights, 10.0 ** (min(row_snr, 40.0) / 10.0) / 32.0,
                                                             4000.0, 6000.0, c_own))
                    sig_z_ang = float(slant * np.cos(angle) * np.hypot(sig_ang / max(np.cos(angle), 1e-6), roll_rad))

                    # Arm 0: deployed gradient prior (0.017 /s, sigma_g = 0.05 /s)
                    z0 = core.ray_depth_arcs(z_own, angle, slant, d0, c0, water)
                    s0_ref = elev.refraction_sigma(slant, c_own, GRADIENT_SIGMA)
                    s0_tot = float(np.hypot(sig_z_ang, s0_ref))

                    # Arm 1: unanchored supplied (scalar sigma = 2.5 m/s)
                    z1 = core.ray_depth_arcs(z_own, angle, slant, lad1["depth"], lad1["speed"], water)
                    s1_ref = core.live_profile_depth_sigma(z_own, angle, slant, lad1["depth"], lad1["speed"],
                                                           lad1["sigma"], GRADIENT_SIGMA, water, True)
                    s1_tot = float(np.hypot(sig_z_ang, s1_ref))

                    # Arm 2a: anchored supplied + depth-dependent sigma_profile_m_s
                    z2 = core.ray_depth_arcs(z_own, angle, slant, lad2["depth"], lad2["speed"], water)
                    s2_ref = core.live_profile_depth_sigma(z_own, angle, slant, lad2["depth"], lad2["speed"],
                                                           lad2["sigma"], GRADIENT_SIGMA, water, True)
                    s2_tot = float(np.hypot(sig_z_ang, s2_ref))

                    # Arm 2b: anchored supplied + sigma_profile_m_s + ensemble
                    zs_ens = [z2] + [core.ray_depth_arcs(z_own, angle, slant, wp2e["depth"], m, water) for m in wp2e["ensemble"]]
                    ens_lo, ens_hi = float(min(zs_ens)), float(max(zs_ens))

                    cases.append({
                        "water": w_name, "own_depth_m": z_own, "target_depth_m": z_t, "range_m": r, "surface_bounces": n_surf,
                        "arm0_prior": {"depth_m": z0, "error_m": z0 - z_t, "refraction_sigma_m": s0_ref, "depth_sigma_m": s0_tot},
                        "arm1_unanchored": {"depth_m": z1, "error_m": z1 - z_t, "refraction_sigma_m": s1_ref, "depth_sigma_m": s1_tot},
                        "arm2_anchored": {"depth_m": z2, "error_m": z2 - z_t, "refraction_sigma_m": s2_ref, "depth_sigma_m": s2_tot,
                                          "ensemble_m": [ens_lo, ens_hi]},
                    })

    by_range = {}
    for r in q72_ranges:
        rc = [c for c in cases if c["range_m"] == r]
        entry = {"cases": len(rc)}
        for arm in ("arm0_prior", "arm1_unanchored", "arm2_anchored"):
            errs = np.array([abs(c[arm]["error_m"]) for c in rc])
            rsigs = np.array([c[arm]["refraction_sigma_m"] for c in rc])
            tsigs = np.array([c[arm]["depth_sigma_m"] for c in rc])
            honest_2sig = int(np.sum(errs <= 2.0 * tsigs + 0.5))
            # Submerged (>= 60 m) separated from surface (<= 10 m) at 2-sigma without misclassifying a 4 m surface ship as submerged:
            sub_cases = [c for c in rc if c["target_depth_m"] >= 60.0]
            surf_cases = [c for c in rc if c["target_depth_m"] == 4.0]
            sub_clear = sum(1 for c in sub_cases if c[arm]["depth_m"] - 2.0 * c[arm]["depth_sigma_m"] > 10.0)
            surf_false_sub = sum(1 for c in surf_cases if c[arm]["depth_m"] - 2.0 * c[arm]["depth_sigma_m"] > 10.0)
            d_arm = {
                "median_abs_error_m": float(np.median(errs)),
                "worst_abs_error_m": float(np.max(errs)),
                "median_refraction_sigma_m": float(np.median(rsigs)),
                "median_depth_sigma_m": float(np.median(tsigs)),
                "within_2sigma": honest_2sig,
                "within_2sigma_frac": float(honest_2sig / len(rc)),
                "submerged_ge60m_separated_2sigma": f"{sub_clear}/{len(sub_cases)}",
                "surface_4m_false_submerged_2sigma": f"{surf_false_sub}/{len(surf_cases)}",
            }
            if arm == "arm2_anchored":
                in_ens_or_2sig = int(sum(
                    1 for c in rc
                    if abs(c[arm]["error_m"]) <= 2.0 * c[arm]["depth_sigma_m"] + 0.5
                    or (c[arm]["ensemble_m"][0] - 2.0 * (c[arm]["depth_sigma_m"] - c[arm]["refraction_sigma_m"]) - 0.5
                        <= c["target_depth_m"]
                        <= c[arm]["ensemble_m"][1] + 2.0 * (c[arm]["depth_sigma_m"] - c[arm]["refraction_sigma_m"]) + 0.5)
                ))
                spans = np.array([c[arm]["ensemble_m"][1] - c[arm]["ensemble_m"][0] for c in rc])
                d_arm["median_ensemble_span_m"] = float(np.median(spans))
                d_arm["within_ensemble_or_2sigma"] = in_ens_or_2sig
                d_arm["within_ensemble_or_2sigma_frac"] = float(in_ens_or_2sig / len(rc))
            entry[arm] = d_arm
        by_range[str(int(r))] = entry

    out = {"build": "popoto_face_3x32", "ranges_m": list(q72_ranges), "target_depths_m": list(z_targets),
           "own_depths_m": list(own_depths), "by_range": by_range, "cases_count": len(cases)}
    if bellhop and os.environ.get("GPUSONAR_BELLHOP"):
        out["bellhop_livechain_parity"] = q72_bellhop_chain()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bellhop", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--q72", action="store_true", help="run the Q72 1.7-12 km anchored pre-mission profile study")
    ap.add_argument("--q72-out", help="optional JSON output path for --q72")
    a = ap.parse_args()
    if a.q72:
        Q = q72_study(bellhop=a.bellhop)
        print("Q72 popoto_face_3x32 (1.7-12 km, z_true in [4,30,60,150,300] m, z_own in [50,225] m, 4 ocean perturbations):")
        print("Range | Arm 0 (prior 0.05/s) med/worst |dz|, sig, 2sig, sub_sep | Arm 1 (unanc 2.5 m/s) med/worst |dz|, sig, 2sig, sub_sep | Arm 2 (anc+sig(z)+ens) med/worst |dz|, sig, 2sig/ens, sub_sep")
        for r_key, e in Q["by_range"].items():
            a0, a1, a2 = e["arm0_prior"], e["arm1_unanchored"], e["arm2_anchored"]
            print(f"{float(r_key)/1000:4.1f}k | "
                  f"{a0['median_abs_error_m']:5.1f}/{a0['worst_abs_error_m']:5.1f} m, ±{a0['median_depth_sigma_m']:6.1f} m, {a0['within_2sigma']:2d}/{e['cases']}, {a0['submerged_ge60m_separated_2sigma']} | "
                  f"{a1['median_abs_error_m']:5.1f}/{a1['worst_abs_error_m']:5.1f} m, ±{a1['median_depth_sigma_m']:6.1f} m, {a1['within_2sigma']:2d}/{e['cases']}, {a1['submerged_ge60m_separated_2sigma']} | "
                  f"{a2['median_abs_error_m']:5.1f}/{a2['worst_abs_error_m']:5.1f} m, ±{a2['median_depth_sigma_m']:6.1f} m, {a2['within_2sigma']:2d}({a2['within_ensemble_or_2sigma']:2d})/{e['cases']}, {a2['submerged_ge60m_separated_2sigma']}")
        for b in Q.get("bellhop_livechain_parity", []):
            print(f"Bellhop 3x32 {b['range_m']/1000:.1f} km (z_true={b['target_depth_m']:.0f} m): " +
                  " | ".join(f"{k}: z={v['depth_m_cpp']:.2f}±{v['depth_sigma_m']:.2f} m (err={v['error_m']:+.2f} m, |py-cpp|={v['py_cpp_depth_diff_m']:.4f} m)"
                             for k, v in b["arms"].items()))
        if a.q72_out:
            Path(a.q72_out).write_text(json.dumps(Q, indent=2) + "\n")
        return
    R = study()
    if a.bellhop:
        if not os.environ.get("GPUSONAR_BELLHOP"):
            sys.exit("--bellhop needs GPUSONAR_BELLHOP")
        R["bellhop_pings"] = bellhop_pings()
    elif OUT.exists():
        old = json.loads(OUT.read_text())
        if "bellhop_pings" in old:
            R["bellhop_pings"] = old["bellhop_pings"]
    S = R["summary"]
    for est in ("multipath", "elevation", "fused"):
        print(f"\n{est}: median |error| / median sigma m (given of cases with the paths; within 2 sigma; within ensemble)")
        for label, row in S[est].items():
            cells = []
            for r in RANGES:
                e = row[str(int(r))]
                if not e["depth_given"]:
                    cells.append(f"none of {e['cases_with_the_paths']}")
                else:
                    cells.append(f"{e['median_abs_error_m']:.1f}/{e['median_sigma_m']:.1f} ({e['depth_given']} of {e['cases_with_the_paths']}; {e['within_two_sigma']}"
                                 + (f"; {e['within_ensemble']})" if "within_ensemble" in e else ")"))
            print(f"  {label:58s} " + " | ".join(cells))
    print("\ntrue water:", json.dumps(S["true_water"]))
    print("\nstage-2 rerun (first arrivals, bounces included): within 2 sigma / within the ensemble's span / either, of cases")
    for label, row in R["stage2_rerun"].items():
        print(f"  {label:58s} " + " | ".join(f"{e['within_two_sigma']}/{e['within_ensemble']}/{e['within_either']} of {e['cases']}" for e in row.values()))
    for row in R.get("bellhop_pings", []):
        print(f"Bellhop ping, target {row['target_depth_m']:.0f} m at {row['range_m'] / 1000:.0f} km: " + "; ".join(
            f"{k.split(':')[0]}: " + (f"{v['depth_m']:.1f} +- {v['sigma_m']:.1f}" if v["depth_m"] is not None else v["reason"]) for k, v in row["rungs"].items()))
    if not a.no_write:
        OUT.write_text(json.dumps(copy.deepcopy(R), indent=1) + "\n")
        print("wrote", OUT)


if __name__ == "__main__":
    main()
