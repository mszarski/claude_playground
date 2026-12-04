"""Item 7 of sonar-xp9i (docs/tasks/FLS_REFRACTION.md): what today's chain, which images with one sound speed, loses
when the water has a thermocline. Called by tools/fls_refraction_study.py `measure`.

For each FLS scene and its isovelocity twin: the scene's objects replaced by 0 dB points at their centres (a mesh
scene keeps its meshes, without seabed or reverberation, so that the peak is the object's), one ping, no noise,
imaged by recon.fan_image (the FLS chain: delay-and-sum on a range x bearing fan at the record's one sound speed).
Per target: the peak's range and bearing against the straight-line truth (range: slant distance from the array
centre; bearing: the cone angle asin(u_y) a line array measures) and against the twin's peak; the peak power
against the twin's (loss, dB); the -3 dB area of the peak against the twin's (defocus). Simulated, at an
illustrative profile (ours): it says how large the effects are on this geometry, not what a real water does.
"""

from __future__ import annotations

import copy
import warnings

import numpy as np

HOST = None


def _run(cfg):
    from gpusonar.sim.simulator import run_scenario
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_scenario(cfg)        # the default engine (C++ when built; both are held equal since phase 2)


def _points_cfg(name, keep_meshes=False):
    from gpusonar.config import load_scenario_config
    cfg = copy.deepcopy(load_scenario_config(name, None, expand=False))
    targets = {}
    scene = []
    for item in cfg["scene"]:
        if item["type"] == "sphere":
            targets[item["label"]] = list(item["centre"])
            scene.append({"type": "points", "label": item["label"], "positions": [list(item["centre"])], "target_strength_db": 0.0})
        elif item["type"] == "mesh":
            targets[item["label"]] = list(item["origin"])
            if keep_meshes:
                scene.append(item)
            else:
                scene.append({"type": "points", "label": item["label"], "positions": [list(item["origin"])], "target_strength_db": 0.0})
    cfg["scene"] = scene
    cfg["reverberation"] = []
    cfg["receiver"] = {"adc": False}
    cfg["pings"] = {"count": 1, "interval": 0.5}
    return cfg, targets


def _peak(power, ranges, bearings, r0, b0, dr, db):
    m = (np.abs(ranges - r0) <= dr)[:, None] & (np.abs(bearings - b0) <= db)[None, :]
    sub = np.where(m, power, -1.0)
    i, j = np.unravel_index(np.argmax(sub), power.shape)
    half = (sub >= 0.5 * power[i, j])
    # the -3 dB region connected to the peak (a flood fill on the local window)
    from scipy import ndimage
    lab, _ = ndimage.label(half)
    area = float(np.sum(lab == lab[i, j]) * (ranges[1] - ranges[0]) * np.radians(bearings[1] - bearings[0]) * ranges[i])
    return float(ranges[i]), float(bearings[j]), float(power[i, j]), area


def _fan(records, ranges, bearings, **kw):
    import gpusonar as gs
    from gpusonar import recon
    return np.abs(recon.fan_image(records, ranges, np.radians(bearings), interp="sinc", window="hann",
                                  backend=gs.core.Backend.Host, **kw).image) ** 2


def _profile(cfg):
    env = cfg["environment"]
    return {"depth_m": env["profile"]["depth_m"], "speed_m_s": env["profile"]["speed_m_s"],
            "water_depth_m": env["water_depth_m"]}


def measure_scene(name: str, keep_meshes=False, window_m=6.0, window_deg=4.0) -> list[dict]:
    rows = []
    cfg, targets = _points_cfg(name, keep_meshes)
    twin, _ = _points_cfg(name + "_iso", keep_meshes)
    rec_p = _run(cfg).records
    rec_i = _run(twin).records
    sonar = np.asarray(rec_i[0].rx_positions()).mean(axis=0)
    for label, centre in targets.items():
        d = np.asarray(centre, dtype=float) - sonar
        r_true = float(np.linalg.norm(d))
        b_true = float(np.degrees(np.arcsin(d[1] / r_true)))
        ranges = np.arange(r_true - window_m, r_true + 3.0 * window_m, 0.02)
        bearings = np.arange(b_true - window_deg, b_true + window_deg, 0.05)
        pi = _fan(rec_i, ranges, bearings)
        pp = _fan(rec_p, ranges, bearings)
        pc = _fan(rec_p, ranges, bearings, sound_speed_profile=_profile(cfg), image_depth=float(centre[2]))
        ri, bi, wi, ai = _peak(pi, ranges, bearings, r_true, b_true, 1.0, 1.0)
        rp, bp, wp, ap = _peak(pp, ranges, bearings, r_true, b_true, window_m, window_deg)
        corrected = None
        if np.max(pc) > 0.0:
            # the direct echo: within 1 m and 1 degree of the twin's peak (the strongest within the whole window, which
            # may be another path, is reported beside it)
            rc, bc, wc, ac = _peak(pc, ranges, bearings, ri, bi, 1.0, 1.0)
            rs, bs, ws, _ = _peak(pc, ranges, bearings, r_true, b_true, window_m, window_deg)
            corrected = {"strongest_in_window": {"range_error_m": round(rs - ri, 3), "bearing_error_deg": round(bs - bi, 3),
                                                 "peak_loss_db": round(10.0 * np.log10(ws / wi), 2)},
                         "peak_range_m": round(rc, 3), "peak_bearing_deg": round(bc, 3),
                         "range_error_m": round(rc - ri, 3), "bearing_error_deg": round(bc - bi, 3),
                         "range_error_vs_truth_m": round(rc - r_true, 3), "bearing_error_vs_truth_deg": round(bc - b_true, 3),
                         "peak_loss_db": round(10.0 * np.log10(wc / wi), 2), "defocus_area_ratio": round(ac / ai, 2)}
        # in the profile the strongest echo near the target may be a bounce path (no direct one in a shadow zone)
        rows.append({"scene": name, "target": label, "centre_m": centre,
                     "true_range_m": round(r_true, 3), "true_bearing_deg": round(b_true, 3),
                     "iso_peak_range_m": round(ri, 3), "iso_peak_bearing_deg": round(bi, 3),
                     "profile_peak_range_m": round(rp, 3), "profile_peak_bearing_deg": round(bp, 3),
                     "range_error_m": round(rp - ri, 3), "bearing_error_deg": round(bp - bi, 3),
                     "range_error_vs_truth_m": round(rp - r_true, 3), "bearing_error_vs_truth_deg": round(bp - b_true, 3),
                     "peak_loss_db": round(10.0 * np.log10(wp / wi), 2),
                     "defocus_area_ratio": round(ap / ai, 2),
                     "profile_level_at_twin_peak_db": round(10.0 * np.log10(max(pp[np.argmin(np.abs(ranges - ri)), np.argmin(np.abs(bearings - bi))], 1e-300) / wi), 1),
                     "corrected": corrected})
    return rows


def shadow_boundary(out: dict) -> None:
    """The last range with a direct path at the sonar's depth (24 m) and at 22 m: the refracted provider, the fan
    code (python/gpusonar/raytrace.py) and Bellhop (when GPUSONAR_BELLHOP is set), on 1 m spacing."""
    import os
    from gpusonar import raytrace
    from gpusonar.sim import refraction as rf
    z, c = [0.0, 18.0, 25.0, 60.0], [1512.0, 1512.3, 1497.3, 1497.0]
    prof = rf.LayeredProfile(z, c, 60.0)
    res = []
    ranges = np.arange(100.0, 300.0, 1.0)
    for zt in (24.0, 22.0):
        sol = rf.solve(prof, 24.0, np.full(len(ranges), zt), ranges, 0, max_turns=2)
        ours = ranges[np.unique(sol["point"])].max()
        fp = raytrace.Profile(z, c, 60.0)
        lit = [r for r in np.arange(ours - 5.0, ours + 6.0, 1.0)
               if any(e.n_surface == 0 and e.n_bottom == 0 for e in raytrace.eigenrays(fp, 24.0, zt, float(r), max_bounces=0))]
        row = {"target_depth_m": zt, "refracted_last_lit_m": float(ours), "fan_code_last_lit_m": float(max(lit)) if lit else None}
        if os.environ.get("GPUSONAR_BELLHOP"):
            from gpusonar.sim.bellhop import OceanEnvironment, run_bellhop
            env = OceanEnvironment(depth=60.0, ssp_depth=np.array(z), ssp_speed=np.array(c), bottom_speed=1650.0, bottom_density=1.9,
                                   bottom_attenuation=0.8)
            arr = run_bellhop(env, 120.0e3, 24.0, [zt], ranges)
            th = [ranges[i] for i in range(len(ranges)) if np.any((arr.n_surface[0][i] == 0) & (arr.n_bottom[0][i] == 0))]
            row["bellhop_last_lit_m"] = float(max(th))
        res.append(row)
    out["shadow_boundary"] = res


def measure(out: dict) -> None:
    rows = []
    rows += measure_scene("fls_120k_thermocline")
    rows += measure_scene("fls_120k_thermocline_mesh", keep_meshes=True)
    rows += measure_scene("fls_120k_thermocline_obj", keep_meshes=True)
    rows.sort(key=lambda r: -(abs(r["range_error_m"]) + abs(r["peak_loss_db"])))
    out["fls"] = rows
    shadow_boundary(out)
    try:
        from fls_refraction_sas import measure_sas
    except ImportError:
        return
    out["sas"] = measure_sas()


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description=__doc__ + "\nA helper module: run tools/fls_refraction_study.py measure.",
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    raise SystemExit("a helper module: run tools/fls_refraction_study.py measure")
