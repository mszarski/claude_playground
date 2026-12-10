#!/usr/bin/env python3
"""Target strength of the hull forms against aspect: the old `ship_hull` and the new `small_craft_hull` /
`displacement_hull` (sonar-ba7d; tables in docs/tasks/SAS_IMAGE_QUALITY.md section 14). All numbers `ours`.

Cases (each writes one JSON):
  boat    The FLS boat case: fls_170k_cross, free field, one ping, the boat on the surface 150 m ahead, the sonar 20 m
          deep (7.6 degrees from below): the hull's echo energy over that of a 0 dB point at the hull's centre (an
          energy target strength, dB re 1 m), aspect 0 (bow-on) to 180 (stern-on) in 10-degree steps. Variants: the
          scene's Lambert `boat` item; `ship_hull` (deck at the waterline, as the boat_ts table of sonar-lhd7); the
          small craft bare (PO only; PO + 2-bounce SBR) and with skeg/shaft/bladed propeller/rudder (PO + SBR), and
          with a -25 dB diffuse layer on every wet facet (what-if: no source).
  beam    Exact horizontal beam aspect, far field (1000 km), coherent, PO + the item's SBR, at 25 kHz (Urick's band)
          and at the scene's band, for the old and new hull of every wreck scene and the three boats.
  wreck   The wreck scenes' own geometry: each hull item alone, monostatic; (a) at the scene's heading, 9 sonar
          positions on the scene's own track (as section 7 / 13): level = mean over positions of 10 log10 of the
          incoherent echo energy (path loss removed), shares of PO, SBR and the diffuse layer; (b) at the track's
          middle position with the hull turned in 10-degree steps from 0 to 180 degrees of relative heading. Old
          `ship_hull` against `displacement_hull` with the same length, beam, depth, deckhouse, hold, mast, material,
          sagitta, edge and SBR settings.

Edge diffraction is off in every case (as in the scenes).
"""
import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

BOATS = {"closing": (12.0, 3.6, 0.8, 0.0), "crossing": (10.0, 3.2, 0.6, 1.2), "anchor": (9.0, 3.0, 0.6, 1.0)}
WRECKS = ["fls_750k_mesh_harbour_hull", "sas_uhf_mesh_shipwreck", "sas_minsas_mesh_shipwreck", "fls_400k_mesh_shipwreck",
          "fls_330k_mesh_shipwreck", "fls_120k_mesh_shipwreck"]
SAG_170K = 1.1e-3        # lambda / 8 at 170 kHz, as the shipped mesh scenes choose theirs


def new_wreck_item(it: dict) -> dict:
    """The `displacement_hull` in place of a scene's `ship_hull` item: same size, superstructure and settings."""
    out = {k: v for k, v in it.items() if k not in ("shape", "n_waterlines")}
    out["shape"] = "displacement_hull"
    return out


def boat_items(boat: str, aspect: float):
    from gpusonar.sim.scene import _add_boat_mesh  # noqa: F401  (the scene's own mapping, checked to exist)
    L, B, T, keel = BOATS[boat]
    heading = 180.0 - aspect               # aspect 0: bow towards the sonar
    org = [150.0, 0.0, 0.0]
    lam = {"type": "boat", "label": "boat", "origin": org, "length": L, "beam": B, "draft": T, "keel_depth": keel,
           "heading_deg": heading, "count": 250}
    old = {"type": "mesh", "label": "boat", "shape": "ship_hull", "origin": org, "heading_deg": heading, "length_m": L,
           "beam_m": B, "depth_m": T, "deckhouse": False, "cargo_hold": False, "mast": False, "reference": "deck",
           "reflection": 0.85, "sbr_bounces": 2, "cast_shadow": False}
    new = {"type": "mesh", "label": "boat", "shape": "small_craft_hull", "origin": org, "heading_deg": heading,
           "length_m": L, "beam_m": B, "draft_m": T, "reflection": 0.85, "cast_shadow": False, "max_sagitta_m": SAG_170K}
    app = dict(propeller="bladed", shaft=True, rudder=True)
    if keel > 0.0:
        app.update(keel=True, hull_form={"appendages": {"skeg": {"x0": 1 / 3, "x1": 2 / 3, "depth": keel / T}}})
    return {"lambert": lam, "ship_hull": old,
            "new_po": dict(new, sbr_bounces=1), "new_sbr": dict(new, sbr_bounces=2),
            "new_app_po": dict(new, sbr_bounces=1, **app), "new_app_sbr": dict(new, sbr_bounces=2, **app),
            "new_app_sbr_diffuse": dict(new, sbr_bounces=2, diffuse={"mu_db": -25.0, "density": 400.0, "max_down_cos": None}, **app)}


def _boat_cfg(scene):
    return {"name": "boat_ts", "sonar": "fls_170k_cross", "fidelity": "free_field",
            "sonar_overrides": {"receive": {"kind": "baseband", "sample_rate": 40000.0, "window": {"range": [120.0, 180.0]}}},
            "environment": {"base": "coastal_12c", "absorption": "francois_garrison"},
            "platform": {"position": [0.0, 0.0, 20.0], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
            "pings": {"count": 1, "interval": 1.0}, "scene": scene, "receiver": {"adc": False}, "seed": 1}


def case_boat(boats, aspects):
    from gpusonar.sim import run_scenario

    def energy(scene):
        x = np.asarray(run_scenario(_boat_cfg(scene)).records[0].samples.array)
        return float(np.sum(np.abs(x) ** 2))

    out = {}
    for boat in boats:
        T = BOATS[boat][2]
        e0 = energy([{"type": "points", "label": "ref", "positions": [[150.0, 0.0, 0.5 * T]], "target_strength_db": 0.0}])
        for asp in aspects:
            for var, item in boat_items(boat, asp).items():
                out.setdefault(boat, {}).setdefault(var, {})[str(asp)] = round(10.0 * math.log10(energy([item]) / e0 + 1e-30), 1)
            print(boat, asp, {v: out[boat][v][str(asp)] for v in out[boat]}, flush=True)
    return out


def _far_ts(shape, k, d, R=1.0e6):
    d = np.asarray(d, dtype=float) / np.linalg.norm(d)
    tx = R * d
    pts, amp = shape.evaluate(tx, tx, k)
    leg = np.linalg.norm(tx - pts, axis=1)
    a = amp * (R / leg) ** 2 * np.exp(-2j * k * (leg - R))
    db = lambda x: round(20.0 * math.log10(abs(x) + 1e-300), 1)  # noqa: E731
    return db(a.sum()), db(a[:shape.n_po].sum()), db(a[shape.n_po:].sum())


def _shape(item):
    from gpusonar.sim.mesh_targets import MeshShape, mesh_from_config, mesh_roughness
    m = mesh_from_config(item)
    lo, hi = m.bounds
    m = m.transformed(origin=-0.5 * (lo + hi))
    return MeshShape(m, self_shadow=True, sbr_bounces=int(item.get("sbr_bounces", 1)),
                     sbr_max_edge_m=item.get("sbr_max_edge_m"), roughness_rms_m=mesh_roughness(item))


def case_beam(names):
    from gpusonar.config import load_scenario_config
    from gpusonar.sonar import SonarModel
    out = {}
    jobs = []
    for name in names:
        cfg = load_scenario_config(name)
        sonar = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))
        for it in cfg["scene"]:
            if it.get("type") == "mesh" and it.get("shape") == "ship_hull":
                jobs.append((f"{name}/{it['label']}", sonar.center_frequency, sonar.nominal_sound_speed,
                             {"ship_hull": it, "displacement_hull": new_wreck_item(it)}))
    for boat in BOATS:
        its = boat_items(boat, 90.0)
        jobs.append((f"boat_{boat}", 170.0e3, 1500.0, {"ship_hull": its["ship_hull"], "small_craft_hull": its["new_sbr"],
                                                     "small_craft_hull_app": its["new_app_sbr"]}))
    for key, f, c, variants in jobs:
        for var, it in variants.items():
            it = dict(it, heading_deg=0.0, origin=[0.0, 0.0, 0.0])
            sh = _shape(it)
            r = {}
            for tag, fk in (("band", f), ("25k", 25.0e3)):
                r[tag] = _far_ts(sh, 2.0 * math.pi * fk / c, [0.0, 1.0, 0.0])
            r["f_khz"] = round(f / 1e3)
            out.setdefault(key, {})[var] = r
            print(key, var, r, flush=True)
    return out


def _track(cfg):
    plat = cfg["platform"]
    if "legs" in plat:
        leg = plat["legs"][0]
        step = float(plat["speed"]) * float(cfg["pings"]["interval"])
        h = math.radians(float(leg.get("heading_deg", 0.0)))
        n = int(leg["pings"])
        return [np.asarray(leg["start"], float) + k * step * np.array([math.cos(h), math.sin(h), 0.0]) for k in np.linspace(0, n - 1, 9)]
    p = np.asarray(plat["position"], float)
    v = np.asarray(plat.get("velocity", [0, 0, 0]), float)
    n = int(cfg["pings"].get("count", 1))
    dt = float(cfg["pings"].get("interval", 1.0))
    return [p + v * t for t in np.linspace(0, (n - 1) * dt, 9)]


def _energies(sc, tx, f, c):
    pts, amps, _ = sc.evaluate(0.0, tx, tx, f, c)
    amps = np.where(sc.visible(tx, pts), amps, 0.0)
    if np.any(sc.lambert):
        d = tx - pts
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        cc = np.einsum("ij,ij->i", d, sc.normals_at(0.0))
        amps = np.where(sc.lambert, amps * np.clip(cc, 0.0, None), amps)
    return np.abs(amps) ** 2


def _level(it, poss, f, c, density=None):
    """(levels per position, PO, SBR, diffuse energy sums) of one mesh item alone."""
    from gpusonar.sim.scene import build_scene
    from gpusonar.sim.targets import MeshTarget
    from gpusonar.sim.mesh_targets import mesh_diffuse_settings
    n_po = MeshTarget.from_config(dict(it)).mesh_shape.n_po
    spec = dict(it, diffuse=False)
    po = build_scene([spec], np.random.default_rng(1))
    dif = None
    ds = mesh_diffuse_settings(it)
    if ds:
        dd = dict(ds)
        if density is not None:
            dd["density"] = float(density)
        dif = build_scene([dict(it, sbr_bounces=1, diffuse=dd)], np.random.default_rng(1))
    lv, epo, esbr, edif = [], 0.0, 0.0, 0.0
    for tx in poss:
        e = _energies(po, tx, f, c)
        d = float(_energies(dif, tx, f, c)[dif.lambert].sum()) if dif is not None else 0.0
        lv.append(10.0 * math.log10(e.sum() + d + 1e-300))
        epo += float(e[:n_po].sum())
        esbr += float(e[n_po:].sum())
        edif += d
    return lv, epo, esbr, edif


def case_wreck(names, aspects, density):
    from gpusonar.config import load_scenario_config
    from gpusonar.sonar import SonarModel
    out = {}
    for name in names:
        cfg = load_scenario_config(name)
        sonar = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))
        f, c = sonar.center_frequency, sonar.nominal_sound_speed
        poss = _track(cfg)
        for it in cfg["scene"]:
            if it.get("type") != "mesh" or it.get("shape") != "ship_hull":
                continue
            for var, item in (("ship_hull", it), ("displacement_hull", new_wreck_item(it))):
                lv, epo, esbr, edif = _level(item, poss, f, c)
                tot = epo + esbr + edif
                r = {"f_khz": round(f / 1e3), "level_db": round(float(np.mean(lv)), 2), "spread_db": round(float(np.std(lv)), 2),
                     "share_po": round(epo / tot, 3), "share_sbr": round(esbr / tot, 3), "share_diffuse": round(edif / tot, 3)}
                sweep = {}
                mid = [poss[4]]
                for a in aspects:
                    lv1, p1, s1, d1 = _level(dict(item, heading_deg=float(it.get("heading_deg", 0.0)) + a), mid, f, c, density)
                    t1 = p1 + s1 + d1
                    sweep[str(a)] = [round(lv1[0], 1), round(p1 / t1, 2), round(s1 / t1, 2), round(d1 / t1, 2)]
                r["aspect_sweep_mid"] = sweep
                out.setdefault(f"{name}/{it['label']}", {})[var] = r
                print(name, var, {k: v for k, v in r.items() if k != "aspect_sweep_mid"}, sweep, flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", choices=["boat", "beam", "wreck"])
    ap.add_argument("--json", required=True, help="output JSON file")
    ap.add_argument("--boats", default="closing,crossing,anchor")
    ap.add_argument("--scenes", default=",".join(WRECKS))
    ap.add_argument("--step", type=float, default=10.0, help="aspect step, degrees (0 to 180)")
    ap.add_argument("--sweep-density", type=float, default=200.0,
                    help="diffuse points per m^2 in the wreck aspect sweep (its expected energy does not depend on it)")
    a = ap.parse_args(argv)
    warnings.simplefilter("ignore")
    aspects = [float(x) for x in np.arange(0.0, 180.0 + 1e-9, a.step)]
    if a.case == "boat":
        res = case_boat(a.boats.split(","), [int(x) for x in aspects])
    elif a.case == "beam":
        res = case_beam(a.scenes.split(","))
    else:
        res = case_wreck(a.scenes.split(","), aspects, a.sweep_density)
    Path(a.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
