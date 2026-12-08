"""The suite's one frame (sonar-x1jp, D-352): z = 0 at the sea surface, z down, with an explicit water depth.

22 scenes put z = 0 at the seabed (the platform at negative z) until D-352 (docs/SYSTEM_SUMMARY.md section 2 counted them).
They were moved down by their water depth. These tests hold:

- every shipped scenario is in the surface frame: no platform and no placed scatterer above the surface, and none below the
  bed where the scenario states one (buried objects of the `sediment` tier excepted: they lie under its interface);
- the re-frame is a translation: a scene run in the old frame (the current file shifted back up by its water depth, by the
  independent `_to_seabed_frame` below) and in the new frame gives the same pulse-compressed record data, one scene per
  family and tier among the 22 (free-field SAS with motion, mesh FLS, sediment, rail); only the pose z differs, by the depth;
- the sound speed and the tier of each moved scene are what they were.
"""

from __future__ import annotations

import copy
import warnings

import numpy as np
import pytest

from gpusonar import config, environment, recon
from gpusonar.config import load_scenario_config

# The 22 scenes D-352 moved, with their water depths (`ours`, stated in each scene's header).
MOVED = {
    "buried_cylinder": 10.0, "buried_objects": 10.0,
    "fls_120k_mesh_shipwreck": 30.0, "fls_330k_mesh_shipwreck": 30.0, "fls_400k_mesh_shipwreck": 30.0,
    "fls_750k_mesh_harbour_hull": 12.0, "harbour_fls_750k": 12.0,
    "fls_glints_on_sediment": 10.0, "seafloor_objects_fls": 10.0,
    "minefield_sas": 40.0, "wreck_sas": 40.0, "stripmap_points": 40.0,
    "sas_minsas_boulder_field": 40.0, "sas_minsas_mesh_shipwreck": 40.0, "sas_minsas_rocky_ripples": 40.0,
    "sas_minsas_speckle": 40.0, "sas_minsas_survey": 40.0, "sas_uhf_mesh_shipwreck": 40.0,
    "rail_cylinder_glint": 1.684, "rail_objects": 1.684, "rail_points": 1.684, "rail_position_errors": 1.684,
}

_ABS_KEYS = ("position", "centre", "center", "origin", "start", "end", "min", "max")
_LIST_KEYS = ("positions", "waypoints")
_FLOOR_TYPES = ("seafloor", "rocks", "debris")


def _raw(name):
    return load_scenario_config(name, expand=False)


def _bed(cfg) -> float | None:
    """The deepest bed the scenario states: the site's water depth, or a deeper bed along a range profile."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = environment.resolve(cfg.get("environment"), strict=False)
    depths = [env.get("site_water_depth", env.get("water_depth"))]
    ocean = (cfg.get("propagation") or {}).get("environment") or {}
    depths.append(ocean.get("depth"))
    depths += [float(p[1]) for p in ocean.get("bathymetry") or []]
    depths = [float(d) for d in depths if d is not None]
    return max(depths) if depths else None


def _platform_z(cfg) -> list:
    plat = cfg.get("platform") or {}
    zs = [("platform.position", (plat.get("position") or [0.0, 0.0, 0.0])[2])]
    zs += [(f"platform.legs[{i}].start", leg["start"][2]) for i, leg in enumerate(plat.get("legs") or []) if leg.get("start") is not None]
    return [(w, float(z)) for w, z in zs]


def _scatterer_z(cfg) -> list:
    out = []
    for i, item in enumerate(cfg.get("scene") or []):
        where = f"scene[{i}] ({item.get('type')}, {item.get('label', '')})"
        for key in _ABS_KEYS:
            v = item.get(key)
            if isinstance(v, (list, tuple)) and len(v) == 3:
                out.append((f"{where}.{key}", float(v[2])))
        for key in _LIST_KEYS:
            out += [(f"{where}.{key}[{j}]", float(p[2])) for j, p in enumerate(item.get(key) or [])
                    if isinstance(p, (list, tuple)) and len(p) == 3]
        if item.get("type") in _FLOOR_TYPES and item.get("bathymetry") is None:
            out.append((f"{where}.depth", float(item.get("depth", 0.0))))
    return out


@pytest.mark.parametrize("name", config.list_configs("scenarios"))
def test_every_scenario_is_in_the_surface_frame(name):
    """z = 0 at the sea surface, z down: no platform at negative z (above the surface; the old seabed frame put it there),
    no placed scatterer above the surface, and, where the scenario states a bed, neither below it. A `sediment` scene's
    buried objects lie under its interface on purpose; its platform must be above the interface."""
    cfg = _raw(name)
    bed = _bed(cfg)
    wrong = [(w, z) for w, z in _platform_z(cfg) if z < 0.0 or (bed is not None and z >= bed)]
    if cfg.get("fidelity") == "sediment":
        iface = float(cfg["propagation"]["interface_z"])
        wrong += [(w, z) for w, z in _platform_z(cfg) if z >= iface]
        if bed is not None:
            assert iface == pytest.approx(bed), (name, "the sediment interface is the stated bed", iface, bed)
    wrong += [(w, z) for w, z in _scatterer_z(cfg)
              if z < -1e-9 or (bed is not None and cfg.get("fidelity") != "sediment" and z > bed + 1e-9)]
    assert not wrong, f"{name}: not in the surface frame (bed {bed}): {wrong[:6]}"


@pytest.mark.parametrize("name", sorted(MOVED))
def test_a_moved_scene_states_its_depth_keeps_its_tier_and_its_sound_speed(name):
    """Each moved scene states its water depth, its seafloor items lie on it, its tier is the one it had (no surface added
    to a free-field scene) and its sound speed is the one it ran at before (the presets resolve at depth 0, not at the
    sonar's depth, so moving the sonar down does not move it)."""
    raw = _raw(name)
    depth = MOVED[name]
    assert _bed(raw) == pytest.approx(depth)
    for item in raw.get("scene") or []:
        if item.get("type") == "seafloor":
            assert float(item.get("depth", 0.0)) == pytest.approx(depth), (name, item.get("label"))
    assert raw.get("fidelity") in ("free_field", "sediment")
    with warnings.catch_warnings():
        warnings.simplefilter("error")                  # the free-field drop of the bed is stated, not warned
        cfg = load_scenario_config(name)
    before = {k: v for k, v in raw["environment"].items() if k != "water_depth_m"}       # the environment as it was
    assert cfg["environment"]["sound_speed"] == environment.resolve(before, strict=True)["sound_speed"]   # exactly
    if raw["fidelity"] == "free_field":
        assert "environment.water_depth_m" in cfg.get("_environment_stated", [])
    motion = (raw.get("platform") or {}).get("motion") or {}
    if "seafloor_depth" in motion or "dvl_altitude_noise" in motion:
        assert float(motion["seafloor_depth"]) == pytest.approx(depth)


# --- the re-frame is a translation ---------------------------------------------------------------------------------------

def _to_seabed_frame(cfg: dict, depth: float) -> dict:
    """The scene as it was written before D-352: every absolute z up by `depth` (z = 0 back on the bed), the water depth
    and its stated drop taken out. Written independently of the YAML edit, from the scene item types' own keys."""
    old = copy.deepcopy(cfg)
    env = dict(old["environment"])
    env.pop("water_depth_m")
    old["environment"] = env
    over = dict(old.get("environment_overrides") or {})
    over.pop("environment.water_depth_m", None)
    if over:
        old["environment_overrides"] = over
    else:
        old.pop("environment_overrides", None)
    plat = old["platform"]
    if "position" in plat:
        plat["position"] = [plat["position"][0], plat["position"][1], plat["position"][2] - depth]
    for leg in plat.get("legs") or []:
        leg["start"] = [leg["start"][0], leg["start"][1], leg["start"][2] - depth]
    if "seafloor_depth" in (plat.get("motion") or {}):
        plat["motion"]["seafloor_depth"] = plat["motion"]["seafloor_depth"] - depth
    if "interface_z" in (old.get("propagation") or {}):
        old["propagation"]["interface_z"] = old["propagation"]["interface_z"] - depth
    for item in old.get("scene") or []:
        for key in _ABS_KEYS:                       # top-level keys are absolute; `shapes` and edges are relative
            v = item.get(key)
            if isinstance(v, (list, tuple)) and len(v) == 3:
                item[key] = [v[0], v[1], v[2] - depth]
        for key in _LIST_KEYS:
            if item.get(key):
                item[key] = [[p[0], p[1], p[2] - depth] for p in item[key]]
        if item.get("type") in _FLOOR_TYPES and "depth" in item:
            item["depth"] = item["depth"] - depth
    return old


def _small(cfg: dict, pings: int, floor_scale: float) -> dict:
    cfg = copy.deepcopy(cfg)
    if "count" in (cfg.get("pings") or {}):
        cfg["pings"]["count"] = pings
    for leg in cfg["platform"].get("legs") or []:
        leg["pings"] = pings
    if cfg["platform"].get("raster"):
        cfg["platform"]["raster"] = {"x": [-0.15, 0.151, 0.15], "y": [-0.15, 0.151, 0.15]}
    for item in cfg.get("scene") or []:
        if item["type"] == "seafloor":
            item["density"] = float(item["density"]) * floor_scale
        if item["type"] == "volume":
            item["count"] = max(int(item["count"] * floor_scale), 1)
    return cfg


def _records(cfg):
    from gpusonar.sim import run_scenario
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_scenario(cfg).records


# One scene per family and tier among the 22 (pings, seabed density scale): free-field SAS with unknown motion, heave and a
# DVL (wreck_sas); mesh FLS with SBR and shadows (fls_400k_mesh_shipwreck); sediment with fluid penetration under a raster
# (buried_objects: its volume clutter and seabed too); a rail SAS glint (rail_cylinder_glint). Each is cut short so that the
# pair runs in seconds; the cut is the same in both frames.
TRANSLATED = {
    "wreck_sas": (3, 0.005),          # 25 per square metre of its 5000 since sonar-2djs (2.5 of 25 before): cost only
    "fls_400k_mesh_shipwreck": (1, 0.1),
    "buried_objects": (1, 0.2),
    "rail_cylinder_glint": (3, 1.0),
}
# Measured worst |new - old| / peak over every sample of every ping (2026-12-05, CPU, C++ engine): buried_objects 0 (bit
# equal), rail_cylinder_glint 3.8e-8 raw / 1.1e-7 pulse compressed, wreck_sas 7.7e-8 / 1.1e-7, fls_400k_mesh_shipwreck
# 8.4e-8 / 2.0e-7. Not 1e-9: the record holds single-precision samples (float32, relative step 6e-8), and a path length
# computed from positions 30-40 m further from the origin rounds differently in its last double bits, which moves a
# sample by about one float32 step. Ten float32 steps is the bound.
TOLERANCE = 6.0e-7


@pytest.mark.parametrize("name", sorted(TRANSLATED))
def test_the_reframe_is_a_translation_of_the_record(name):
    """The record data in the surface frame are those of the old seabed frame to TOLERANCE of the peak; the pose z differs by
    the depth, the sound speed and the time base do not. The record schema is the same."""
    pings, scale = TRANSLATED[name]
    new_cfg = _small(_raw(name), pings, scale)
    old_cfg = _to_seabed_frame(new_cfg, MOVED[name])
    assert _platform_z(old_cfg)[0][1] < 0.0                    # the shift really puts it back in the seabed frame
    new, old = _records(new_cfg), _records(old_cfg)
    assert len(new) == len(old) > 0
    for a, b in zip(new, old):
        assert a.samples.array.shape == b.samples.array.shape
        assert a.environment.sound_speed == b.environment.sound_speed
        assert a.samples.start_time == b.samples.start_time
        assert a.geometry.rx_pose.position[2] - b.geometry.rx_pose.position[2] == pytest.approx(MOVED[name], abs=1e-9)
        assert a.environment.water_depth == pytest.approx(MOVED[name]) and not np.isfinite(b.environment.water_depth)
        for da, db in zip(a.navigation.dvl, b.navigation.dvl):         # the DVL's altitude is the same
            assert da.altitude == pytest.approx(db.altitude, abs=1e-9)
    raw = _worst(new, old)
    recon.prepare(new)
    recon.prepare(old)
    compressed = _worst(new, old)                                       # pulse compressed (baseband, matched filter)
    print(f"{name}: worst |new - old| / peak: raw {raw:.3e}, pulse compressed {compressed:.3e}")
    assert raw <= TOLERANCE and compressed <= TOLERANCE, (name, raw, compressed)


def _worst(new, old) -> float:
    peak = max(float(np.abs(r.samples.array).max()) for r in old)
    assert peak > 0.0
    return max(float(np.abs(np.asarray(a.samples.array) - np.asarray(b.samples.array)).max()) for a, b in zip(new, old)) / peak
