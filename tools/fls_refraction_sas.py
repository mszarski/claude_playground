"""The SAS part of item 7 of sonar-xp9i (docs/tasks/FLS_REFRACTION.md): stripmap SAS across a thermocline, imaged by
today's chain (recon.sas_image, one sound speed: the record's, the speed at the sonar), against the isovelocity twin.

The scene's point targets alone (no seabed), all 90 pings, no noise; each imaged on the horizontal plane at its own
depth on a 2 mm grid. Per target: the peak's along-track (x) and ground-range (y) position against the truth and the
twin's, the peak power against the twin's (focus loss, dB) and the -3 dB area against the twin's (defocus), the peak searched
within 0.25 m along track and -0.3 to +0.35 m in ground range of the target (its direct echo). Simulated at an
illustrative profile (ours). Called by tools/fls_refraction_study.py `measure`.

Phase 2 adds "corrected": the profile records imaged with the scene's profile (recon.sas_image `sound_speed_profile`,
the kernel's profile correction).
"""

from __future__ import annotations

import copy
import warnings

import numpy as np


def _cfg(name):
    from gpusonar.config import load_scenario_config
    cfg = copy.deepcopy(load_scenario_config(name, None, expand=False))
    pts = {i["label"]: i["positions"][0] for i in cfg["scene"] if i["type"] == "points"}
    cfg["scene"] = [i for i in cfg["scene"] if i["type"] == "points"]
    return cfg, pts


def measure_sas(name: str = "sas_auv_thermocline", pings: int | None = None) -> list[dict]:
    import gpusonar as gs
    from gpusonar import recon
    from gpusonar.sim.simulator import run_scenario
    from scipy import ndimage
    host = gs.core.Backend.Host
    images = {}
    for which in (name, name + "_iso"):
        cfg, pts = _cfg(which)
        if pings is not None:
            cfg["pings"] = dict(cfg["pings"], count=int(pings))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = run_scenario(cfg)     # the default engine (C++ when built; held equal to NumPy since phase 2)
        recon.prepare(res.records, backend=host)
        images[which] = {}
        for label, p in pts.items():
            # around the direct echo only (the bed's copies lie 0.4 m and more further out in ground range,
            # tests/python/test_multipath_scenes.py), on a 2 mm grid
            x = np.arange(p[0] - 0.25, p[0] + 0.25, 0.002)
            y = np.arange(p[1] - 0.3, p[1] + 0.35, 0.002)
            X, Y = np.meshgrid(x, y, indexing="ij")
            plane = np.stack([X, Y, np.full_like(X, float(p[2]))], axis=-1)
            images[which][label] = (X, Y, np.abs(recon.sas_image(res.records, plane, interp="linear", backend=host)) ** 2)
            if which == name:
                env = cfg["environment"]
                prof = {"depth_m": env["profile"]["depth_m"], "speed_m_s": env["profile"]["speed_m_s"],
                        "water_depth_m": env["water_depth_m"]}
                images.setdefault("corrected", {})[label] = (X, Y, np.abs(recon.sas_image(
                    res.records, plane, interp="linear", backend=host, sound_speed_profile=prof)) ** 2)
    rows = []
    for label, p in _cfg(name)[1].items():
        out = {"scene": name, "target": label, "position_m": p}
        for which, key in ((name + "_iso", "iso"), (name, "profile"), ("corrected", "corrected")):
            X, Y, im = images[which][label]
            i = int(np.argmax(im))
            half = im >= 0.5 * im.flat[i]
            lab, _ = ndimage.label(half)
            area = float(np.sum(lab == lab.flat[i]) * 4e-6)
            out[key] = {"x_m": round(float(X.flat[i]), 3), "y_m": round(float(Y.flat[i]), 3), "peak": float(im.flat[i]), "area_m2": round(area, 5)}
        out["along_track_shift_m"] = round(out["profile"]["x_m"] - out["iso"]["x_m"], 3)
        out["ground_range_shift_m"] = round(out["profile"]["y_m"] - out["iso"]["y_m"], 3)
        out["iso_error_vs_truth_m"] = [round(out["iso"]["x_m"] - p[0], 3), round(out["iso"]["y_m"] - p[1], 3)]
        out["focus_loss_db"] = round(10.0 * np.log10(out["profile"]["peak"] / out["iso"]["peak"]), 2)
        out["defocus_area_ratio"] = round(out["profile"]["area_m2"] / out["iso"]["area_m2"], 2)
        out["corrected_along_track_shift_m"] = round(out["corrected"]["x_m"] - out["iso"]["x_m"], 3)
        out["corrected_ground_range_shift_m"] = round(out["corrected"]["y_m"] - out["iso"]["y_m"], 3)
        out["corrected_focus_loss_db"] = round(10.0 * np.log10(out["corrected"]["peak"] / out["iso"]["peak"]), 2)
        out["corrected_defocus_area_ratio"] = round(out["corrected"]["area_m2"] / out["iso"]["area_m2"], 2)
        for key in ("iso", "profile", "corrected"):
            out[key].pop("peak")
        rows.append(out)
    rows.sort(key=lambda r: -abs(r["focus_loss_db"]))
    return rows


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description=__doc__ + "\nA helper module: run tools/fls_refraction_study.py measure.",
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    raise SystemExit("a helper module: run tools/fls_refraction_study.py measure")
