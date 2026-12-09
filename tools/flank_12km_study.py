#!/usr/bin/env python3
"""The 12 km design point, measured through the chain on simulated pings: one, two and three rows on the face.

    tools/flank_12km_study.py [--quick]        # writes docs/design/flank_12km.json
    tools/flank_12km_study.py --wind --out F   # opt-in (sonar-h8wx): the eigenray cases with the site's wind on the surface
                                               # bounces (the scenes' `_wind` twins) in place of the shipped flat surface

For each row count (sonars flank_long_range, flank_long_range_2row, flank_long_range_3row) the ship-sized mover of
the `flank_12km` scenario is put at 12 km in

    flank_12km_woa_<site>_<season>                       flank_12km's geometry at 6 real places, WOA23 summer and winter water (--group real_sites)
    flank_12km_summer_profile, flank_12km_winter_profile  flank_12km's geometry over an illustrative profile (own paths; sonar-h8wx)
    each flank_env_* environment, the ship moved to 12 km (own paths)
    flank_12km (100 m of isovelocity water over sand)    the constant-speed CONTROL, and with image-source paths (runs anywhere)
                                                           (--merge adds to the file; --no-envs leaves the environments out)
    the same without reverberation                         image-source: what reverberation costs at 12 km

Printed and written (`worst_first`) with the varying-profile cases first, worst first, then the control, then the
image-source references. The cases labelled "Bellhop" (labels kept: they key the committed JSON) run the scenes' own eigenray paths: `paths: own`
(our tracer) since D-361, so they need no Bellhop; only a case whose scene asks for `paths: bellhop` needs it, and is then
listed under `not_run` when Bellhop is not found (sonar-h8wx; before, every eigenray case was skipped without Bellhop).
The JSON field `bellhop` keeps its name and means: the eigenray cases were run (`eigenray_cases_run`, the same).

With --classes (the target classes of configs/builds/targets and the depth planner's own depths; written under `class_cases`):

    the ship in non-ducting water (surface image only)     array at 10 m, and at the depth tools/flank_depth_planner.py recommends
    a submerged mover at 6 and 12 km, the same water       the `large_submerged` class at speed, array at the depth that holds it and the ship
    the same mover at 12 km in 100 m over sand             Bellhop (three rows only: each case takes minutes)
    a 100 m x 10 m rigid cylinder crossing at 6 km         the simulator's aspect-dependent glint (sim/targets.py): seen only near broadside

every one with NO sound-speed profile knowledge (the deployment files as shipped: the bottom rung of the ladder) and scored for
track confirmation, class, speed, heading, and whether the true depth lies within two of the reported sigmas.

and the pings go through the C++ chain with the stage's deployment file. Reported per case: on which pings the ship is
detected and at what SNR over the local background, the ping at which a track on it is confirmed, the class of that
track, the other tracks' classes, and (with rows) the elevation, its candidates and the depth read for it.
Scenarios: configs/scenarios/flank_12km_2row.yaml and flank_12km_3row.yaml are the stacked-row variants of
flank_12km; the environments are moved to 12 km by overrides here (their own files keep their ranges).
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from gpusonar.config import list_configs, load_scenario_config, load_yaml  # noqa: E402
from gpusonar.live import LiveChain  # noqa: E402
from gpusonar.sim import run_scenario  # noqa: E402
from gpusonar.sim.bellhop import find_bellhop  # noqa: E402

SONAR = {1: "flank_long_range", 2: "flank_long_range_2row", 3: "flank_long_range_3row"}
DEPLOY = {1: "flank_vehicle", 2: "flank_face_2row", 3: "flank_vehicle_elevation"}
SCENARIO = {1: "flank_12km", 2: "flank_12km_2row", 3: "flank_12km_3row"}
# sonar-h8wx (the owner, 2026-12-08: "make the 12km headline case a varying profile one too, i think site scenes are the
# important ones"): flank_12km's geometry over depth-varying profiles; flank_12km (constant speed) is their control.
PROFILE_SCENES = ("flank_12km_summer_profile", "flank_12km_winter_profile")
# The owner (2026-12-08): the 12 km question at real places, World Ocean Atlas 2023 climatological water (configs/sites.yaml,
# tools/woa_site_profile.py; sonar-pavk). Water depth and bottom are ours (illustrative); the wind is the environments' 5 m/s.
REAL_SITES = tuple(f"flank_12km_woa_{s}_{season}" for s in ("boston_mass_bay", "sydney_shelf", "giuk_denmark_strait", "giuk_iceland_faroe",
                                                            "med_west_gulf_of_lion", "med_east_levantine") for season in ("summer", "winter"))
GROUPS = ("all", "real_sites", "profiles", "sites", "control")
CONTROL_LABEL = "flank_12km: 100 m isovelocity over sand, own paths (constant-speed control)"
# sonar-h8wx: the eigenray cases were labelled "Bellhop" although they run `paths: own` since D-361; files written before
# carry the old labels (docs/design/flank_12km.json), which --merge renames on reading
LEGACY_LABELS = {"flank_12km: 100 m isovelocity over sand, Bellhop": CONTROL_LABEL}


def current_label(label: str) -> str:
    return LEGACY_LABELS.get(label, label.replace(" at 12 km, Bellhop", " at 12 km, own paths"))


def moved(cfg: dict, range_m: float) -> dict:
    """The case with the ship moved along its line of sight to `range_m` (y), the receive window and the eigenray grid with it
    (--range: at what range a case is detected; sonar-h8wx)."""
    cfg = copy.deepcopy(cfg)
    for item in cfg["scene"]:
        if "positions" in item:
            item["positions"] = [[p[0], float(range_m), p[2]] for p in item["positions"]]
    cfg.setdefault("sonar_overrides", {}).setdefault("receive", {})["window"] = {"range": [range_m - 700.0, range_m + 700.0]}
    if cfg.get("fidelity") == "eigenray":
        cfg["propagation"]["max_range"] = float(range_m + 1200.0)
    return cfg


def image_source(cfg: dict) -> dict:
    """The scenario with straight-ray image-source paths (two bounces) in place of Bellhop: runs anywhere."""
    cfg = copy.deepcopy(cfg)
    env = (cfg.get("propagation") or {}).get("environment") or {}
    cfg["fidelity"] = "image_source"
    cfg["propagation"] = {"surface_z": 0.0, "bottom_z": float(env.get("depth", 100.0)), "max_order": 2,
                          "bottom": {"speed": float(env.get("bottom_speed", 1650.0)), "density": float(env.get("bottom_density", 1.9)),
                                     "attenuation": float(env.get("bottom_attenuation", 0.8))}}
    return cfg


def at_12km(env_name: str, rows: int) -> dict:
    """A flank_env_* scenario with the array of `rows` rows and the ship moved to 12 km (window, Bellhop range and
    ping interval as flank_12km's)."""
    cfg = load_scenario_config(env_name)
    ref = load_scenario_config("flank_12km")
    cfg["sonar"] = SONAR[rows]
    cfg["sonar_overrides"] = copy.deepcopy(ref["sonar_overrides"])
    cfg["scene"] = copy.deepcopy(ref["scene"])
    cfg["pings"] = copy.deepcopy(ref["pings"])
    for key in ("max_range", "range_step"):
        cfg["propagation"][key] = ref["propagation"][key]
    return cfg


def with_rows(name: str, rows: int) -> dict:
    """A flank_12km_*_profile scene with the array, platform and ship of the row count's flank_12km scenario (its own water)."""
    cfg = load_scenario_config(name)
    ref = load_scenario_config(SCENARIO[rows])
    for key in ("sonar", "sonar_overrides", "platform", "scene", "pings"):
        cfg[key] = copy.deepcopy(ref[key])
    return cfg


def role(label: str) -> str:
    if label.split(":")[0] in REAL_SITES:
        return "real site (WOA23)"
    if label.split(":")[0] in PROFILE_SCENES:
        return "varying profile (illustrative)"
    if label.startswith("flank_env_"):
        return "varying profile (shipped site scene)"
    if label.startswith(CONTROL_LABEL.split(" (")[0]):
        return "constant speed (control)"
    return "image-source paths (straight rays; reference)"


def worst_first(cases: dict) -> list:
    """One row per case and row count: the varying-profile cases first, worst first (fewest pings detected, then lowest median
    SNR), then the constant-speed control, then the image-source references."""
    order = {"real site (WOA23)": 0, "varying profile (illustrative)": 1, "varying profile (shipped site scene)": 2, "constant speed (control)": 3}
    rows = [{"case": label, "rows": int(r), "role": role(label), "pings_detected": res.get("pings_detected"), "pings": res.get("pings"),
             "median_snr_db": res.get("median_snr_db"), "track_confirmed_at_ping": res.get("track_confirmed_at_ping"), "error": res.get("error"),
             "pings_on_bearing": res.get("pings_on_bearing"), "median_on_bearing_snr_db": res.get("median_on_bearing_snr_db"),
             "median_on_bearing_range_error_m": res.get("median_on_bearing_range_error_m"),
             "median_in_gate_range_error_m": res.get("median_in_gate_range_error_m"), "median_in_gate_snr_db": res.get("median_in_gate_snr_db"),
             "range_mapping": res.get("range_mapping")}
            for label, by in cases.items() for r, res in by.items()]
    return sorted(rows, key=lambda x: (order.get(x["role"], 4), x["pings_detected"] if x["pings_detected"] is not None else -1,
                                       x["median_snr_db"] if x["median_snr_db"] is not None else -1e9, x["case"], x["rows"]))


def eigenray_runs(cfg: dict) -> bool:
    """Whether an eigenray case can run here: its paths are our own tracer (`paths: own`, every shipped eigenray scene since
    D-361 / D-379), or it asks for Bellhop (`paths: bellhop`) and Bellhop is found. Until sonar-h8wx the tool required
    Bellhop for every eigenray case, so without it they were skipped silently (the owner, 2026-12-08)."""
    paths = (cfg.get("propagation") or {}).get("paths") or "own"          # omitted: own (D-379, make_eigenray_provider)
    return paths != "bellhop" or find_bellhop() is not None


def water_depth(cfg: dict):
    prop = cfg.get("propagation") or {}
    if "bottom_z" in prop and prop["bottom_z"] is None:
        return None                                                              # no bottom: the chain is told no water depth
    return float((prop.get("environment") or {}).get("depth", prop.get("bottom_z", 100.0)))


MOVER_TS_DB = 33.0        # dB, the submerged mover as a whole: inside the `large_submerged` class's ASSUMED range (25 to 41.5 dB). A parameter, not a measurement
MOVER_DEPTH_M = 150.0     # m: inside the class's assumed depth range
SHIP_POINT_TS_DB = 18.0   # the flank_12km scenario's ship: five points of +18 dB


def planned_depths() -> dict:
    """Own depths from the depth plan of the three-row face in non-ducting water: the ship's best, and the one that holds the ship and
    the large submerged class together."""
    from gpusonar import buildspec as bs
    from gpusonar import depthplan
    spec = bs.load("flank_face_3x32")
    env = next(e for e in bs.environments_of(spec) if e["name"] == "deep_no_bottom_return")
    P = depthplan.plan(bs.derive(spec), env, bs.target_classes_of(spec), keep_grid=False)
    return {"ship": P["classes"]["ship"]["recommended"]["own_depth_m"], "both": P["together"]["ship + large_submerged"]["best_own_depth_m"], "environment": env["name"]}


def class_scenario(rows: int, what: str, range_m: float, own_depth: float, bellhop: bool = False) -> dict:
    """A class scenario built on flank_12km's files: `what` is ship, mover or cylinder. Non-ducting water: image-source paths with the
    surface only (no bottom), surface reverberation, ambient noise at 5 m/s. `bellhop`: flank_12km's own water (100 m over sand)."""
    cfg = load_scenario_config(SCENARIO[rows])
    cfg["name"] = f"flank_class_{what}_{range_m / 1e3:g}km_{rows}row"
    cfg["sonar_overrides"]["receive"]["window"] = {"range": [range_m - 700.0, range_m + 700.0]}
    cfg["platform"]["position"] = [0.0, 0.0, float(own_depth)]
    cfg["pings"] = {"count": 6, "interval": round(2.0 * (range_m + 700.0) / 1500.0 + 1.2, 1)}
    cfg.pop("truth", None)
    if not bellhop:
        cfg["fidelity"] = "image_source"
        cfg["propagation"] = {"surface_z": 0.0, "bottom_z": None, "max_order": 1}
        cfg["reverberation"] = [{"boundary_z": 0.0, "model": "chapman_harris", "wind_speed": 5.0}]
    xs = [740.0, 770.0, 800.0, 830.0, 860.0]
    if what == "ship":
        cfg["scene"] = [{"type": "points", "label": "ship", "positions": [[x, range_m, 4.0] for x in xs], "target_strength_db": SHIP_POINT_TS_DB, "velocity": [-6.0, 0.0, 0.0]}]
    elif what == "mover":
        z = MOVER_DEPTH_M if not bellhop else 60.0
        per_point = MOVER_TS_DB - 10.0 * np.log10(5.0)                           # five points that add in power to the whole
        cfg["scene"] = [{"type": "points", "label": "submerged mover", "positions": [[x - 40.0 + 25.0 * i, range_m, z] for i, x in enumerate([800.0] * 5)],
                         "target_strength_db": float(per_point), "velocity": [-8.0, 0.0, 0.0]}]
    elif what == "cylinder":
        # the hull along its track, crossing the sonar's broadside: at the middle ping the perpendicular from the sonar meets the hull
        v = -8.0
        mid = 0.5 * (cfg["pings"]["count"] - 1) * cfg["pings"]["interval"]
        x0 = 1.5 * mid - v * mid                                                 # where the hull is at the first ping so that it is abeam of the sonar (moving at 1.5 m/s) mid-run
        cfg["scene"] = [{"type": "target", "label": "cylinder 100 m x 10 m", "origin": [float(x0), range_m, MOVER_DEPTH_M], "velocity": [v, 0.0, 0.0], "heading_deg": 0.0,
                         "shapes": [{"shape": "cylinder", "start": [-50.0, 0.0, 0.0], "end": [50.0, 0.0, 0.0], "radius": 5.0, "resolved": True, "spacing": 0.06}]}]
    else:
        raise ValueError(what)
    return cfg


def _recorded(cfg: dict) -> dict:
    """sonar-iiql: with --range-mapping flat the records carry no profile either (`profile_known: false`), as every record
    before sonar-iiql: so `imaging_profile: scene` takes no cast from them and the run is the one before, end to end."""
    if RANGE_MAPPING == "flat" and cfg.get("environment") is not None:
        env = cfg["environment"]
        cfg["environment"] = dict(env, profile_known=False) if isinstance(env, dict) else {"base": env, "profile_known": False}
    return cfg


def chain_for(rows: int, depth: float) -> dict:
    chain = load_yaml(ROOT / "configs" / "deploy" / f"{DEPLOY[rows]}.yaml")["chain"]
    chain.pop("sync", None)                                                  # these pings are at baseband with ideal clocks
    if chain.get("elevation"):
        chain["elevation"] = dict(chain["elevation"], water_depth=depth)             # None: no bottom, no depth bound for two rows
    chain["range_mapping"] = dict(chain.get("range_mapping") or {}, mode=RANGE_MAPPING,                # sonar-iiql: the file's section kept,
                                  **({"water_depth_m": depth} if depth else {}))                     # the site's bed, not a guess
    return chain


def _span(d: dict) -> tuple:
    """The ranges a detection covers. The chain's detector (cell_statistic: multiscale) reports ONE detection for a group of
    arrivals: `range_m` is its energy-weighted mean, `first_range_m` its first arrival and `extent_m` what it spans; a detection
    without those fields is a point."""
    ext = float(d.get("extent_m") or 0.0)
    lo = float(d["first_range_m"]) if d.get("first_range_m") is not None else float(d["range_m"]) - 0.5 * ext
    return lo, max(lo + ext, float(d["range_m"]))


RANGE_MAPPING = "auto"     # --range-mapping (sonar-iiql): the chain's echo-time-to-range mapping; flat reproduces the runs before it
BACKEND, SIM_BACKEND = "host", "host"      # --backend, --sim-backend (opt-in): the chain's and the simulator's; host as every committed run


def _sim_backend():
    from gpusonar import core
    return core.Backend.Cuda if SIM_BACKEND == "cuda" else core.Backend.Host


def measure(cfg: dict, rows: int, engine: str = "cpp") -> dict:
    """Simulate, run the chain, score the ship. A detection is the ship's when the ranges it covers (`_span`) reach the ship's
    own to within 20 m: with many bounced arrivals merged into one detection its mean range lies behind the ship by a share of
    its extent. A track is the ship's within 30 m of the ship or of the ranges its detection covers on that ping."""
    t0 = time.time()
    records = run_scenario(_recorded(copy.deepcopy(cfg)), backend=_sim_backend()).records
    t_sim = time.time() - t0
    ship = cfg["scene"][0]
    pos0 = np.asarray(ship["positions"] if "positions" in ship else [ship["origin"]], dtype=float)
    vel = np.asarray(ship.get("velocity", [0, 0, 0]), dtype=float)
    interval = float(cfg["pings"]["interval"])
    chain = chain_for(rows, water_depth(cfg))
    with LiveChain(dict(chain, engine=engine, backend=BACKEND)) as live:
        reports = live.run(records)
    out = {"rows": rows, "pings": len(reports), "ping_interval_s": interval, "simulate_seconds": round(t_sim, 1),
           "chain_seconds_per_ping": float(np.median([r["processing_seconds"] for r in reports])), "per_ping": []}
    confirmed_at = None
    for k, rep in enumerate(reports):
        own = np.asarray(rep["ownship_xyz"])
        pos = pos0 + vel * interval * k
        rng = np.linalg.norm(pos - own, axis=1)
        brg = np.degrees(np.arctan2(pos[:, 0] - own[0], pos[:, 1] - own[1]))
        near = [d for d in rep["detections"] if d["snr_db"] is not None and _span(d)[0] <= rng.max() + 20.0 and _span(d)[1] >= rng.min() - 20.0
                and brg.min() - 1.5 <= d["bearing_deg"] <= brg.max() + 1.5]
        best = max(near, key=lambda d: d["snr_db"]) if near else None
        reach = max([_span(d)[1] for d in near], default=float(rng.max()))            # how far behind the ship its own detection extends on this ping
        tracks = [t for t in rep["tracks"] if rng.min() - 30.0 <= t["range_m"] <= max(rng.max(), reach) + 30.0]
        if tracks and confirmed_at is None:
            confirmed_at = k + 1
        row = {"detected": best is not None, "snr_db": best["snr_db"] if best else None, "detections": len(rep["detections"]),
               "range_error_m": (best["range_m"] - float(rng.mean())) if best else None, "bearing_error_deg": (best["bearing_deg"] - float(brg.mean())) if best else None,
               "first_range_error_m": (_span(best)[0] - float(rng.min())) if best else None, "extent_m": best.get("extent_m") if best else None}
        # sonar-h8wx: the strongest detection on the ship's bearing at ANY range in the window, so that an echo placed off the
        # ship by the record's sound speed (the local speed at the array; a profile's mean along the path differs) is seen and
        # measured instead of counted as a miss. Not used for `detected`, which keeps its 20 m rule.
        beam = [d for d in rep["detections"] if d["snr_db"] is not None and brg.min() - 1.5 <= d["bearing_deg"] <= brg.max() + 1.5]
        ob = max(beam, key=lambda d: d["snr_db"]) if beam else None
        row.update(on_bearing_snr_db=ob["snr_db"] if ob else None, on_bearing_range_error_m=(ob["range_m"] - float(rng.mean())) if ob else None,
                   # sonar-iiql: how the chain turned that detection's time into range (absent: the record's one speed, no profile)
                   on_bearing_range_mapping=(ob.get("range_mapping", "flat") if ob else None), on_bearing_range_flat_m=(ob.get("range_flat_m") if ob else None),
                   on_bearing_first_range_error_m=((ob["first_range_m"] - float(rng.min())) if ob and ob.get("first_range_m") is not None else None),
                   on_bearing_extent_m=(ob.get("extent_m") if ob else None), on_bearing_arrivals=(ob.get("arrivals") if ob else None),
                   on_bearing_range_mapping_sigma_m=(ob.get("range_mapping_sigma_m") if ob else None))
        if best and rows > 1:
            row.update(elevation_deg=best.get("elevation_deg"), elevation_sigma_deg=best.get("elevation_sigma_deg"), ambiguous=best.get("elevation_ambiguous"),
                       candidates=len(best.get("elevation_alternatives_deg") or []) + (best.get("elevation_deg") is not None), depth_m=best.get("depth_m"),
                       depth_sigma_m=best.get("depth_sigma_m"), true_elevation_deg=float(np.degrees(np.arcsin((own[2] - pos[0, 2]) / rng.mean()))), true_depth_m=float(pos[0, 2]))
        out["per_ping"].append(row)
    last = reports[-1]
    own = np.asarray(last["ownship_xyz"])
    pos = pos0 + vel * interval * (len(reports) - 1)
    rng = np.linalg.norm(pos - own, axis=1)
    far = max(float(rng.max()), reach)                                                 # the last ping's: the ship's own detection ends here
    on = [t for t in last["tracks"] if rng.min() - 30.0 <= t["range_m"] <= far + 30.0]
    out["pings_detected"] = sum(1 for r in out["per_ping"] if r["detected"])
    ob = [r for r in out["per_ping"] if r.get("on_bearing_snr_db") is not None]
    out["pings_on_bearing"] = len(ob)
    out["median_on_bearing_snr_db"] = float(np.median([r["on_bearing_snr_db"] for r in ob])) if ob else None
    out["median_on_bearing_range_error_m"] = float(np.median([r["on_bearing_range_error_m"] for r in ob])) if ob else None
    # sonar-iiql: the in-gate detection (the strongest whose covered ranges reach the ship within 20 m) and the on-bearing
    # strongest (any range) are different detections; both columns, so that they are not confused
    gate = [r for r in out["per_ping"] if r["detected"]]
    out["median_in_gate_range_error_m"] = float(np.median([r["range_error_m"] for r in gate])) if gate else None
    out["median_in_gate_snr_db"] = float(np.median([r["snr_db"] for r in gate])) if gate else None
    out["range_mapping"] = sorted({str(r.get("on_bearing_range_mapping")) for r in ob})        # sonar-iiql: per case, which mapping the chain used
    out["median_snr_db"] = float(np.median([r["snr_db"] for r in out["per_ping"] if r["detected"]])) if out["pings_detected"] else None
    out["track_confirmed_at_ping"] = confirmed_at
    out["track_on_ship"] = [{"kind": t["kind"], "speed_m_s": t["speed_m_s"], "vx": t["vx"], "depth_m": t.get("depth_m")} for t in on]
    out["true_velocity_m_s"] = vel.tolist()
    out["own_depth_m"], out["true_depth_m"] = float(own[2]), float(pos0[0, 2])
    movers = [t for t in on if t["kind"] == "mover"]
    best_t = max(movers or on, key=lambda t: t.get("mean_snr_db") or 0.0) if on else None
    if best_t is not None:
        vx, vy = best_t["vx"], best_t.get("vy", 0.0)
        out["track"] = {"kind": best_t["kind"], "speed_error_m_s": float(np.hypot(vx, vy) - np.hypot(vel[0], vel[1])),
                        "heading_error_deg": float(np.degrees(np.angle(np.exp(1j * (np.arctan2(vy, vx) - np.arctan2(vel[1], vel[0])))))),
                        "depth_m": best_t.get("depth_m"), "depth_sigma_m": best_t.get("depth_sigma_m"), "depth_profile_source": best_t.get("depth_profile_source"),
                        "true_depth_within_two_sigma": (None if best_t.get("depth_m") is None or not best_t.get("depth_sigma_m") else
                                                        bool(abs(best_t["depth_m"] - pos0[0, 2]) <= 2.0 * best_t["depth_sigma_m"]))}
    out["pings_with_several_possible_elevations"] = sum(1 for r in out["per_ping"] if r.get("detected") and (r.get("candidates") or 0) > 1)
    out["depth_profile_sources"] = sorted({str(d.get("depth_profile_source")) for rep in reports for d in rep["detections"] if d.get("depth_profile_source") is not None})
    out["track_kinds"] = {k: sum(1 for t in last["tracks"] if t["kind"] == k) for k in sorted({t["kind"] for t in last["tracks"]})}
    later = [t for t in last["tracks"] if t["range_m"] > far + 30.0]
    out["later_arrivals"] = {"tracks": len(later), "classified_multipath": sum(1 for t in later if t["kind"] == "multipath")}
    return out


def class_cases(args, out_path: Path) -> int:
    R = json.loads(out_path.read_text()) if out_path.exists() else {"cases": {}}
    depths = planned_depths()
    C = R.setdefault("class_cases", {})
    C.update(planned_own_depths_m=depths, mover={"target_strength_db": MOVER_TS_DB, "depth_m": MOVER_DEPTH_M, "speed_m_s": 8.0,
                                                  "note": "five points adding in power to the whole; inside the large_submerged class's ASSUMED range"},
             profile_knowledge="none: the deployment files as shipped (the bottom rung of the profile ladder)", cases=C.get("cases", {}), not_run=[])
    for rows in (int(x) for x in args.rows.split(",")):
        cases = [("ship at 12 km, non-ducting water, array at 10 m", class_scenario(rows, "ship", 12000.0, 10.0)),
                 (f"ship at 12 km, non-ducting water, array at the planned depth", class_scenario(rows, "ship", 12000.0, depths["ship"])),
                 ("submerged mover at 12 km, non-ducting water, array at the depth that holds both", class_scenario(rows, "mover", 12000.0, depths["both"])),
                 ("submerged mover at 6 km, non-ducting water, array at the depth that holds both", class_scenario(rows, "mover", 6000.0, depths["both"]))]
        if rows == 3:
            cases.append(("rigid cylinder 100 m x 10 m crossing broadside at 6 km, non-ducting water", class_scenario(rows, "cylinder", 6000.0, depths["both"])))
            if not args.quick and eigenray_runs(class_scenario(rows, "mover", 12000.0, 30.0, bellhop=True)):
                cases.append(("submerged mover (60 m deep) at 12 km, 100 m over sand, Bellhop, array at 30 m", class_scenario(rows, "mover", 12000.0, 30.0, bellhop=True)))
        elif rows == 2 and "bellhop, rows 1 and 2" not in " ".join(C["not_run"]):
            C["not_run"].append("the submerged mover in 100 m over sand with Bellhop, rows 1 and 2 (minutes each); the cylinder, rows 1 and 2")
        for label, cfg in cases:
            t0 = time.time()
            try:
                res = measure(cfg, rows)
            except Exception as exc:  # noqa: BLE001
                res = {"rows": rows, "error": f"{type(exc).__name__}: {exc}"}
            C["cases"].setdefault(label, {})[str(rows)] = res
            print(f"rows {rows}  {label:80s} " + (res.get("error") or f"detected {res['pings_detected']}/{res['pings']}, SNR {res['median_snr_db']}, track at ping {res['track_confirmed_at_ping']}, "
                  f"{res.get('track')}, several elevations on {res['pings_with_several_possible_elevations']} pings") + f"  ({time.time() - t0:.0f} s)", flush=True)
            if not args.no_write:
                out_path.write_text(json.dumps(R, indent=2, default=float) + "\n")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="image-source cases only")
    ap.add_argument("--rows", default="1,2,3")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--merge", action="store_true", help="keep the cases already in the file and add or replace the ones run now")
    ap.add_argument("--no-envs", action="store_true", help="leave out the flank_env_* environments (each takes minutes with Bellhop)")
    ap.add_argument("--classes", action="store_true", help="only the target-class cases (ship at depth, submerged mover, cylinder): written under class_cases, the rest of the file kept")
    ap.add_argument("--backend", choices=("host", "cuda", "auto"), default="host", help="the chain's backend (opt-in; default host, as every committed run)")
    ap.add_argument("--sim-backend", choices=("host", "cuda"), default="host", help="the simulator's backend (opt-in; default host)")
    ap.add_argument("--range-mapping", choices=("auto", "flat"), default="auto", help="sonar-iiql: the chain's echo time to range: auto (default: "
                    "through the record's sound-speed profile when it carries one) or flat (the records carry no profile and the chain maps with the "
                    "record's one speed: the runs before sonar-iiql)")
    ap.add_argument("--range", type=float, help="opt-in (sonar-h8wx): every case with the ship moved to this range (m), window and grid with it; for where an undetected case is detected (use with --out)")
    ap.add_argument("--group", choices=GROUPS, default="all", help="which cases (sonar-h8wx): all (default; real sites first, then the illustrative profiles, the "
                    "flank_env_* sites, the control and the image-source references), or one group alone")
    ap.add_argument("--wind", action="store_true", help="opt-in (sonar-h8wx): the eigenray scenes with the site's wind on their surface bounces (as their _wind twins) "
                    "in place of the shipped flat surface; with --out, so the committed JSON stays the flat-surface one")
    ap.add_argument("--out", help="the JSON to write (and, with --merge or --classes, to start from; default docs/design/flank_12km.json)")
    args = ap.parse_args(argv)
    if args.wind:
        # sonar-h8wx (opt-in; the owner, 2026-12-08: wind is additive): the eigenray scenes as their `_wind` twins, the
        # flat-surface override dropped, so the surface bounces take the site's wind. The default keeps the shipped flat surface.
        global load_scenario_config
        _load = load_scenario_config

        def load_scenario_config(name, *a, **k):
            cfg = _load(name, *a, **k)
            over = cfg.get("environment_overrides") or {}
            if cfg.get("fidelity") == "eigenray" and "propagation.wind_speed" in over:
                cfg["propagation"].pop("wind_speed", None)
                over.pop("propagation.wind_speed")
                if not over:
                    cfg.pop("environment_overrides")
            return cfg
    global BACKEND, SIM_BACKEND, RANGE_MAPPING
    BACKEND, SIM_BACKEND = args.backend, args.sim_backend
    RANGE_MAPPING = args.range_mapping
    out_path = Path(args.out) if args.out else ROOT / "docs" / "design" / "flank_12km.json"
    if args.classes:
        return class_cases(args, out_path)
    # "bellhop" (the field name kept for the committed files and tools that read them): whether the eigenray cases were run,
    # on our own tracer (`paths: own`) or on Bellhop as each scene says; not whether Bellhop was found (sonar-h8wx)
    R = {"bellhop": not args.quick, "eigenray_cases_run": not args.quick, "surface": "site wind (--wind)" if args.wind else "flat (shipped)", "ship": "five points of +18 dB over 120 m at 4 m depth, crossing at 6 m/s (the flank_12km scenario's)", "cases": {}}
    if args.merge and out_path.exists():
        R["cases"] = {current_label(k): v for k, v in json.loads(out_path.read_text())["cases"].items()}
    if out_path.exists() and "class_cases" in json.loads(out_path.read_text()):
        R["class_cases"] = json.loads(out_path.read_text())["class_cases"]          # the other half of the file (--classes): kept, as --classes keeps this half
    R["not_run"] = []
    envs = [] if args.no_envs else sorted(n for n in list_configs("scenarios") if n.startswith("flank_env_") and not n.endswith(("_wind", "_woa", "_spline")))   # option twins (sonar-pygu _spline) are not sites
    if args.no_envs:
        R["not_run"].append(f"rows {args.rows}: the flank_env_* environments (left out with --no-envs)")
    for rows in (int(x) for x in args.rows.split(",")):
        base = load_scenario_config(SCENARIO[rows])
        cases = []
        quiet = image_source(base)
        quiet.pop("reverberation", None)
        if not args.quick:
            # the varying-profile cases first (sonar-h8wx), then the flank_env_* sites, then the constant-speed control
            g = args.group
            more = [(f"{n}: WOA23 site, own paths", with_rows(n, rows)) for n in REAL_SITES] if g in ("all", "real_sites") else []
            more += [(f"{n}: 100 m over sand, depth-varying profile, own paths", with_rows(n, rows)) for n in PROFILE_SCENES] if g in ("all", "profiles") else []
            more += [(f"{n} at 12 km, own paths", at_12km(n, rows)) for n in envs] if g in ("all", "sites") else []
            more += [(CONTROL_LABEL, base)] if g in ("all", "control") else []
            for label, c in more:
                if eigenray_runs(c):
                    cases.append((label, c))
                else:
                    R["not_run"].append(f"rows {rows}: {label} (asks for paths: bellhop and Bellhop is not found)")
        if args.group == "all":
            cases += [("flank_12km: 100 m isovelocity over sand, image-source paths", image_source(base)), ("the same without reverberation (noise only)", quiet)]
        if args.range:
            cases = [(label.replace(" at 12 km", "") + f" (ship at {args.range / 1e3:g} km)", moved(c, args.range)) for label, c in cases]
        for label, cfg in cases:
            t0 = time.time()
            try:
                res = measure(cfg, rows)
            except Exception as exc:  # noqa: BLE001
                res = {"rows": rows, "error": f"{type(exc).__name__}: {exc}"}
            R["cases"].setdefault(label, {})[str(rows)] = res
            print(f"rows {rows}  {label:62s} " + (res.get("error") or f"detected on {res['pings_detected']}/{res['pings']} pings, SNR {res['median_snr_db']}, "
                  f"track at ping {res['track_confirmed_at_ping']}, on ship {[t['kind'] for t in res['track_on_ship']]}, kinds {res['track_kinds']}, "
                  f"on its bearing {res.get('pings_on_bearing')}/{res['pings']} at SNR {res.get('median_on_bearing_snr_db')}, range error {res.get('median_on_bearing_range_error_m')} m (the on-bearing strongest); in gate: range error "
                  f"{res.get('median_in_gate_range_error_m')} m at SNR {res.get('median_in_gate_snr_db')} (the in-gate strongest); range mapping {res.get('range_mapping')}") + f"  ({time.time() - t0:.0f} s)", flush=True)
            R["worst_first"] = worst_first(R["cases"])
            if not args.no_write:
                out_path.write_text(json.dumps(R, indent=2, default=float) + "\n")
    print("\nworst first (real sites, then illustrative profiles, then shipped site scenes, then the constant-speed control, then image-source references):")
    for x in worst_first(R["cases"]):
        print(f"  {x['role']:28s} rows {x['rows']}  {x['case']:62s} " + (x["error"] or f"detected {x['pings_detected']}/{x['pings']}, median SNR {x['median_snr_db']}; on its bearing {x['pings_on_bearing']}, "
                                                         f"SNR {x['median_on_bearing_snr_db']}, range error {x['median_on_bearing_range_error_m']} m (on-bearing strongest); in gate "
                                                         f"{x.get('median_in_gate_range_error_m')} m at SNR {x.get('median_in_gate_snr_db')}; mapping {x.get('range_mapping')}"), flush=True)
    # say which row counts an environment was not run with (a --merge run of some rows leaves the others out)
    missing = {}
    for label, by in R["cases"].items():
        for r in ("1", "2", "3"):
            if r not in by:
                missing.setdefault(r, []).append(label.split(" at ")[0])
    for r, labels in sorted(missing.items()):
        R["not_run"].append(f"{r} row{'s' if r != '1' else ''}: " + ", ".join(labels) + " (each Bellhop case takes 1 to 10 minutes here)")
    if not args.no_write:
        out_path.write_text(json.dumps(R, indent=2, default=float) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
