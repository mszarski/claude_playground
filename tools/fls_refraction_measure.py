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


def _refine(axis, logp, i):
    """Three-point parabolic peak of log power along one axis (the grid value at an edge)."""
    if i <= 0 or i >= len(axis) - 1:
        return float(axis[i])
    a, b, c = logp[i - 1], logp[i], logp[i + 1]
    den = a - 2.0 * b + c
    off = 0.5 * (a - c) / den if den < 0.0 else 0.0
    return float(axis[i] + np.clip(off, -0.5, 0.5) * (axis[1] - axis[0]))


def _peak3d(vol):
    """The volume's peak (fls3d.Fls3dVolume): slant range, bearing, elevation (deg, + down), each from the volume's
    maximum over the other two axes refined by a parabola on log power (the vertical beam is wide and the matched range
    changes with elevation through a profile: read on a 2.5 mm range grid, the range sampling does not move the
    elevation; tests/python/test_fls3d_profile.py `_peak`), the world position on the straight spherical fan, the peak
    power and the -3 dB volume connected to it (m^3)."""
    p = vol.power
    k, j, i = np.unravel_index(np.argmax(p), p.shape)
    prof = [np.log(np.maximum(p.max(axis=ax), 1e-300)) for ax in ((0, 1), (0, 2), (1, 2))]
    r = _refine(vol.ranges_m, prof[0], int(np.argmax(prof[0])))
    b = _refine(vol.bearings_deg, prof[1], int(np.argmax(prof[1])))
    e = _refine(vol.elevations_deg, prof[2], int(np.argmax(prof[2])))
    er, br = np.radians(e), np.radians(b) + vol.heading_rad
    xyz = vol.origin + r * np.array([np.cos(er) * np.cos(br), np.cos(er) * np.sin(br), np.sin(er)])
    # every voxel at or above half the peak in the window, connected or not: through a profile the matched range moves
    # with elevation by more than one 2.5 mm range step per 0.2 degree, so the -3 dB region is a tilted ridge that a
    # connected-component count cuts into single slices (it gave the in-thermocline target 0.04 of the twin's volume;
    # ours, measured). In these one-ping point images nothing else in the window reaches -3 dB.
    blob = p >= 0.5 * p[k, j, i]
    dr = vol.ranges_m[1] - vol.ranges_m[0]
    db, de = np.radians(vol.bearings_deg[1] - vol.bearings_deg[0]), np.radians(vol.elevations_deg[1] - vol.elevations_deg[0])
    cell = (vol.ranges_m[None, None, :] ** 2) * np.cos(vol.elevations_rad)[:, None, None] * dr * db * de
    volume = float(np.sum(np.broadcast_to(cell, p.shape)[blob]))
    return {"range_m": r, "bearing_deg": b, "elevation_deg": e, "xyz": xyz, "power": float(p[k, j, i]),
            "volume_m3": volume, "edge": bool(k in (0, p.shape[0] - 1) or j in (0, p.shape[1] - 1) or i in (0, p.shape[2] - 1))}


def measure_scene_3d(name: str, window_m=1.0, window_deg=1.0, window_el_deg=6.0) -> list[dict]:
    """An FLS that measures elevation (fls_330k_3d, a 16 x 64 planar array): image_fls3d's full volumetric
    backprojection of the scene's targets as 0 dB points (one ping, no noise) for the isovelocity twin, the thermocline
    imaged with one speed (today), and the thermocline with the profile correction (every voxel at its own depth: no
    assumed depth). Per target, against the twin's peak and against the truth: slant range, bearing, elevation, depth
    (z of the peak on the straight fan) and ground range, peak loss (dB), -3 dB volume ratio. Peaks refined by a
    three-point parabola on log power along each axis (grid 2.5 mm, 0.1 deg, 0.2 deg; `_peak3d`)."""
    from gpusonar import fls3d
    cfg, targets = _points_cfg(name)
    twin, _ = _points_cfg(name + "_iso")
    rec_p = _run(cfg).records
    rec_i = _run(twin).records
    sonar = np.asarray(rec_i[0].rx_positions()).mean(axis=0)
    rows = []
    for label, centre in targets.items():
        d = np.asarray(centre, dtype=float) - sonar
        r_true = float(np.linalg.norm(d))
        b_true = float(np.degrees(np.arctan2(d[1], d[0])))
        e_true = float(np.degrees(np.arcsin(d[2] / r_true)))
        grid = (np.arange(r_true - window_m, r_true + window_m, 0.0025), np.arange(b_true - window_deg, b_true + window_deg, 0.1),
                np.arange(e_true - window_el_deg, e_true + window_el_deg, 0.2))
        kw = dict(interp="linear", backend=None)
        pk = {"iso": _peak3d(fls3d.image_fls3d(rec_i, *grid, **kw)),
              "ignored": _peak3d(fls3d.image_fls3d(rec_p, *grid, **kw)),
              "corrected": _peak3d(fls3d.image_fls3d(rec_p, *grid, sound_speed_profile=_profile(cfg), **kw))}
        row = {"scene": name, "target": label, "centre_m": centre, "true_range_m": round(r_true, 3),
               "true_bearing_deg": round(b_true, 3), "true_elevation_deg": round(e_true, 3),
               "iso_peak": {"range_m": round(pk["iso"]["range_m"], 3), "bearing_deg": round(pk["iso"]["bearing_deg"], 3),
                            "elevation_deg": round(pk["iso"]["elevation_deg"], 3), "depth_m": round(float(pk["iso"]["xyz"][2]), 3),
                            "depth_error_vs_truth_m": round(float(pk["iso"]["xyz"][2]) - centre[2], 3),
                            "at_window_edge": pk["iso"]["edge"]}}
        for key in ("ignored", "corrected"):
            q, t = pk[key], pk["iso"]
            row[key] = {"range_error_m": round(q["range_m"] - t["range_m"], 3),
                        "bearing_error_deg": round(q["bearing_deg"] - t["bearing_deg"], 3),
                        "elevation_error_deg": round(q["elevation_deg"] - t["elevation_deg"], 3),
                        "depth_error_m": round(float(q["xyz"][2] - t["xyz"][2]), 3),
                        "ground_range_error_m": round(float(np.hypot(*(q["xyz"][:2] - sonar[:2])) - np.hypot(*(t["xyz"][:2] - sonar[:2]))), 3),
                        "position_error_m": round(float(np.linalg.norm(q["xyz"] - t["xyz"])), 3),
                        "depth_error_vs_truth_m": round(float(q["xyz"][2]) - centre[2], 3),
                        "peak_loss_db": round(10.0 * np.log10(q["power"] / t["power"]), 2),
                        "volume_ratio": round(q["volume_m3"] / t["volume_m3"], 2),
                        "at_window_edge": q["edge"]}
        rows.append(row)
    rows.sort(key=lambda r: -r["ignored"]["position_error_m"])
    return rows


def measure_fls3d(out: dict) -> None:
    """sonar-cto5: the elevation-measuring FLS scene (fls_330k_3d_thermocline), appended to the measurement as
    `fls3d`; and image_fls3d's separable method refusing the option."""
    out["fls3d"] = measure_scene_3d("fls_330k_3d_thermocline")


def _narrow_peak(records, ranges, bearings, r0, b0, dr, db, **kw):
    """One steer cycle (records of n1..n4) imaged on one fan; the cycle's peak (maximum over steers) near (r0, b0) and
    the narrow-mode elevation there (recon/mills_cross.py)."""
    import gpusonar as gs
    from gpusonar.recon import mills_cross
    # replica_window "none": the window the committed `narrow` rows were measured with (D-344); cycle_images' default is
    # "hann" since sonar-z7v9, so it is named here to keep the committed JSON reproducible (re-measuring with Hann: a follow-up).
    imgs = mills_cross.cycle_images(records, ranges, np.radians(bearings), interp="sinc", window="hann",
                                    replica_window="none", backend=gs.core.Backend.Host, **kw)
    both = mills_cross.combine_steers(imgs)
    m = (np.abs(ranges - r0) <= dr)[:, None] & (np.abs(bearings - b0) <= db)[None, :]
    i, j = np.unravel_index(np.argmax(np.where(m, both, -1.0)), both.shape)
    est = mills_cross.narrow_elevation(imgs, records) if not kw else None
    return i, j, both, est


def measure_scene_narrow(name: str, window_m=3.0, window_deg=3.0) -> list[dict]:
    """sonar-v3at: narrow mode of the Mills-cross FLS supplies the depth the profile correction needs (D-332 used the
    true depth, which a line array cannot measure). The scene's targets as 0 dB points, one steer cycle (four pings,
    n1..n4) with the platform STOPPED (a moving platform shifts the targets between pings: tests/python/
    test_mills_cross.py), no noise; for the thermocline and its isovelocity twin. Per target: the elevation measured
    at the cycle's peak (positive down) against the straight-line truth; the depth from it on a straight ray
    (range sin(elevation)) and traced along the launch angle through the profile (`launch_depth`); then the cycle
    imaged with the profile correction at the narrow-mode depth, against the correction at the true depth and against
    no correction (peak range and bearing against the twin's)."""
    from gpusonar.recon import mills_cross
    rows = []
    cfg, targets = _points_cfg(name)
    twin, _ = _points_cfg(name + "_iso")
    for c_ in (cfg, twin):
        c_["pings"] = {"count": 4, "interval": 0.5}
        c_["platform"] = {**c_.get("platform", {}), "velocity": [0.0, 0.0, 0.0]}
    rec_p = _run(cfg).records
    rec_i = _run(twin).records
    sonar = np.asarray(rec_i[0].rx_positions()).mean(axis=0)
    z_tx = float(np.asarray(rec_p[0].tx_position(0.0))[2])
    prof = _profile(cfg)
    c_rec = float(rec_p[0].environment.sound_speed)
    for label, centre in targets.items():
        d = np.asarray(centre, dtype=float) - sonar
        r_true = float(np.linalg.norm(d))
        b_true = float(np.degrees(np.arcsin(d[1] / r_true)))
        e_true = float(np.degrees(np.arcsin(d[2] / r_true)))
        ranges = np.arange(r_true - window_m, r_true + 3.0 * window_m, 0.02)
        bearings = np.arange(b_true - window_deg, b_true + window_deg, 0.05)
        row = {"scene": name, "target": label, "centre_m": centre, "true_range_m": round(r_true, 3),
               "true_bearing_deg": round(b_true, 3), "true_elevation_deg": round(e_true, 3)}
        peaks = {}
        for key, recs in (("iso", rec_i), ("profile", rec_p)):
            i, j, both, est = _narrow_peak(recs, ranges, bearings, r_true, b_true, window_m, window_deg)
            el = float(np.degrees(est.elevation_rad[i, j]))
            straight = float(est.depth_m[i, j])
            traced = mills_cross.launch_depth(prof if key == "profile" else _profile(twin), z_tx, np.radians(el),
                                              float(ranges[i]), c_rec)
            peaks[key] = (float(ranges[i]), float(bearings[j]), float(both[i, j]))
            row[key] = {"peak_range_m": round(float(ranges[i]), 3), "peak_bearing_deg": round(float(bearings[j]), 3),
                        "elevation_deg": round(el, 3), "elevation_error_deg": round(el - e_true, 3),
                        "fit_residual": round(float(est.residual[i, j]), 4),
                        "depth_straight_m": round(straight, 3), "depth_straight_error_m": round(straight - centre[2], 3),
                        "depth_traced_m": round(traced, 3), "depth_traced_error_m": round(traced - centre[2], 3)}
        ri, bi, wi = peaks["iso"]
        for key, depth in (("corrected_at_narrow_depth", row["profile"]["depth_traced_m"]),
                           ("corrected_at_true_depth", float(centre[2]))):
            i, j, both, _ = _narrow_peak(rec_p, ranges, bearings, ri, bi, 1.0, 1.0,
                                         sound_speed_profile=prof, image_depth=depth)
            seen = both[i, j] > 0.0
            row[key] = {"image_depth_m": round(depth, 3), "range_error_m": round(float(ranges[i]) - ri, 3) if seen else None,
                        "bearing_error_deg": round(float(bearings[j]) - bi, 3) if seen else None,
                        # None: nothing within 1 m and 1 deg of the twin's peak (no direct path: a shadow zone)
                        "peak_loss_db": round(10.0 * np.log10(both[i, j] / wi), 2) if both[i, j] > 0.0 else None}
        rp, bp, wp = peaks["profile"]
        row["uncorrected"] = {"range_error_m": round(rp - ri, 3), "bearing_error_deg": round(bp - bi, 3),
                              "peak_loss_db": round(10.0 * np.log10(wp / wi), 2)}
        rows.append(row)
    return rows


def measure_narrow(out: dict) -> None:
    """sonar-v3at: the Mills-cross narrow-mode scene (fls_120k_cross_narrow_thermocline), as `narrow`."""
    out["narrow"] = {"status": "ours: simulated, illustrative profile; platform stopped for the steer cycle",
                     "rows": measure_scene_narrow("fls_120k_cross_narrow_thermocline")}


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
    measure_fls3d(out)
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
