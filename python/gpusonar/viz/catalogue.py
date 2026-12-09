"""The scenario catalogue as the pictures see it: each scenario's family, the ping a page shows, the platform's
track over the whole run, and the thinning a slow scene gets on a CPU (docs/tasks/VISUALIZATION.md section 2.2, V2).

Families are those of docs/handoff/SIMULATION.md section 4 (the last heading split in two: fjord water and water
that changes with range), written out here by name so that a picture never depends on parsing a document; the test
`test_every_scenario_has_a_family` checks the two agree. Nothing here changes a scenario file: a page's choices are
overrides for that page's own run, and the page says which.
"""

from __future__ import annotations

import copy

import numpy as np

# (family, short name for files, scenarios). Order: the order of SIMULATION.md section 4.
FAMILIES = [
    ("Point targets", "point_targets", (
        "point_grid_l12_5d", "point_grid_p4_2v", "point_grid_fls_300k", "point_grid_fls_750k", "point_grid_sas_auv",
        "point_grid_sas_rail", "point_grid_flank_32", "point_grid_flank_8", "point_grid_flank_8_low",
        "point_grid_flank_4x8", "pool_wires_l12_5d", "stripmap_points", "rail_points", "rail_position_errors")),
    ("Forward-looking sonar", "fls", (
        "pool_fls_l12_5d", "pool_fls_p4_2v", "harbour_fls_750k", "seafloor_objects_fls", "fls_120k_transit",
        "fls_170k_transit", "fls_330k_transit", "fls_120k_cluttered_seabed", "fls_120k_rough_surface",
        "fls_170k_traffic", "fls_glints_on_sediment", "fls_highlight_target_aspect", "fls_120k_quay_multipath",
        "pool_fls_p4_2v_walls", "fls_120k_mesh_shipwreck", "fls_330k_mesh_shipwreck", "fls_400k_mesh_shipwreck",
        "fls_750k_mesh_harbour_hull", "fls_170k_ship_wake_curtain", "fls_330k_3d_avoidance",
        "fls_120k_thermocline", "fls_120k_thermocline_iso", "fls_120k_thermocline_mesh", "fls_120k_thermocline_mesh_iso",
        "fls_120k_thermocline_obj", "fls_120k_thermocline_obj_iso", "fls_330k_3d_thermocline",
        "fls_330k_3d_thermocline_iso", "fls_120k_transit_line", "fls_120k_cluttered_seabed_line",
        "fls_120k_thermocline_line", "fls_120k_cross_narrow_avoidance", "fls_120k_cross_narrow_thermocline",
        "fls_120k_cross_narrow_thermocline_iso", "fls_120k_sea_state_mine", "fls_120k_transit_realenv",
        "fls_170k_traffic_realenv", "fls_120k_thermocline_terrace")),
    ("Synthetic aperture sonar and buried objects", "sas", (
        "wreck_sas", "minefield_sas", "sas_minsas_survey", "sas_minsas_boulder_field", "sas_minsas_rocky_ripples",
        "sas_minsas_speckle", "rail_objects", "rail_cylinder_glint", "buried_cylinder", "buried_objects",
        "sas_auv_multipath", "sas_auv_multipath_free", "sas_minsas_mesh_shipwreck", "sas_uhf_mesh_shipwreck",
        "sas_auv_thermocline", "sas_auv_thermocline_iso", "sas_auv_mesh_multipath", "sas_auv_multipath_realenv",
        "sas_auv_mesh_multipath_realenv")),
    ("Flank array, 32 hydrophones", "flank", (
        "flank_target_1km", "flank_target_5km", "flank_target_10km", "flank_seamount_3d", "flank_patrol",
        "flank_patrol_doppler", "flank_patrol_doppler_underway", "flank_patrol_doppler_tone", "flank_sst_shallow",
        "flank_sst_spread", "flank_seamount_3d_opening", "flank_seamount_3d_opening_nx2d", "flank_level_3d",
        "flank_bank_3d", "flank_level_nx2d", "flank_ridge_3d", "flank_ridge_nx2d", "flank_canyon_3d",
        "flank_canyon_nx2d", "flank_elastic_layered_bottom", "flank_target_1km_realenv", "flank_target_5km_realenv",
        "flank_patrol_wind", "flank_seamount_3d_own3d")),
    ("TR 0702 validation and ASIAEX", "validation", (
        "sst_pursuit", "sst_asiaex", "sst_echo_level", "sst_sediment_reverb", "asiaex_dahl_2004", "asiaex_dahl_2004_realenv")),
    ("Flank 27.5 kHz trials and the first long-range design", "flank_trials", (
        "flank_trial_100m", "flank_trial_1000m", "flank_trial_2000m", "flank_far_mover", "flank_far_mover_doppler",
        "flank_trial_1000m_realenv")),
    ("The 12 km design", "design_12km", (
        "flank_12km", "flank_12km_2row", "flank_12km_3row", "flank_12km_doppler", "flank_12km_two_ships",
        "flank_12km_large_submerged", "flank_12km_large_submerged_tone", "flank_12km_deep", "flank_12km_deep_sea_state_5",
        "flank_env_winter_sand_200m", "flank_env_summer_mud_60m", "flank_env_gravel_30m",
        "flank_env_deep_silt_1000m", "flank_short_range_mode", "flank_12km_ocean_front", "flank_passive_moving_ships",
        "flank_passive_moving_ships_realenv",
        # sonar-h8wx: the wind twins and the two depth-varying profiles of the design point
        "flank_12km_wind", "flank_12km_ocean_front_wind", "flank_env_winter_sand_200m_wind", "flank_env_summer_mud_60m_wind",
        "flank_env_gravel_30m_wind", "flank_env_deep_silt_1000m_wind", "flank_12km_summer_profile", "flank_12km_winter_profile",
        # sonar-pavk: the design point in WOA23 climatological water at six places, two seasons, and four site twins
        "flank_12km_woa_boston_mass_bay_summer", "flank_12km_woa_boston_mass_bay_winter",
        "flank_12km_woa_giuk_denmark_strait_summer", "flank_12km_woa_giuk_denmark_strait_winter",
        "flank_12km_woa_giuk_iceland_faroe_summer", "flank_12km_woa_giuk_iceland_faroe_winter",
        "flank_12km_woa_med_east_levantine_summer", "flank_12km_woa_med_east_levantine_winter",
        "flank_12km_woa_med_west_gulf_of_lion_summer", "flank_12km_woa_med_west_gulf_of_lion_winter",
        "flank_12km_woa_sydney_shelf_summer", "flank_12km_woa_sydney_shelf_winter",
        "flank_env_winter_sand_200m_woa", "flank_env_summer_mud_60m_woa", "flank_env_gravel_30m_woa",
        "flank_env_deep_silt_1000m_woa",
        # sonar-z25q: the long-range face's physics examples (elastic beds, rain noise, a Chen-Millero profile)
        "flank_bottom_chalk", "flank_bottom_moraine", "flank_rain_25mmh", "flank_rain_100mmh", "flank_deep_chen_millero",
        # sonar-pygu: one own-tracer option each; sonar-iiql: the summer scene without the profile in the record
        "flank_12km_gaussbeam", "flank_12km_txpattern", "flank_env_summer_mud_60m_spline",
        "flank_12km_summer_profile_unmeasured")),
    ("Stacked rows", "rows", (
        "flank_elevation_free", "flank_elevation_shallow", "flank_elevation_rehearsal", "flank_face_2row_shallow",
        "flank_elevation_short_range")),
    ("Staged builds", "staged", (
        "flank_testauv_trial_1row", "flank_static_trial_2row", "flank_static_trial_3row", "flank_static_free",
        "flank_static_passing", "flank_trial_sea_state_bubble")),
    ("Direct sound and overload", "direct", (
        "flank_testauv_direct_overload", "flank_testauv_direct_overload_fast",
        "flank_testauv_direct_overload_gain_switch")),
    ("Fjord-type water", "fjord", ("fjord_testauv_trial_1row", "fjord_static_trial_2row", "fjord_static_trial_3row")),
    ("Water that changes with range", "ssp_range", (
        "ssp_front_static_trial_2row", "ssp_front_testauv_trial_1row", "ssp_thermocline_static_trial_3row")),
]

# One page per family is committed (docs/tasks/VISUALIZATION.md question 5): the scenario shown for each. Chosen to
# show the family's propagation at its most particular (ours).
FAMILY_EXAMPLE = {
    "point_targets": "point_grid_flank_32", "fls": "fls_120k_quay_multipath", "sas": "buried_cylinder",
    "flank": "flank_target_1km", "validation": "sst_asiaex", "flank_trials": "flank_trial_100m",
    "design_12km": "flank_env_winter_sand_200m", "rows": "flank_elevation_shallow", "staged": "flank_static_passing",
    "direct": "flank_testauv_direct_overload", "fjord": "fjord_testauv_trial_1row",
    "ssp_range": "ssp_front_testauv_trial_1row",
}


def scenario_family(name: str) -> tuple[str, str]:
    """(family title, short name) of a scenario; ("Other", "other") for a scenario added since this list."""
    for title, short, names in FAMILIES:
        if name in names:
            return title, short
    return "Other", "other"


# Scenes too slow for one page on a 4-core CPU, thinned for the page as tools/gallery.py --quick thins them (its
# factors; ours to reuse here). The page says so. Densities only: one ping is simulated anyway.
QUICK_DENSITY = {
    "pool_fls_l12_5d": 0.1, "pool_fls_p4_2v": 0.1, "harbour_fls_750k": 0.25, "wreck_sas": 0.3, "minefield_sas": 0.3,
    "rail_objects": 0.1, "sas_minsas_survey": 0.5, "sas_minsas_boulder_field": 0.5, "sas_minsas_rocky_ripples": 0.5,
    "sas_minsas_speckle": 0.02, "pool_fls_p4_2v_walls": 0.1,
    "fls_120k_quay_multipath": 0.1,          # not in the gallery: ours (one ping takes 2 min on this CPU unthinned)
    "sas_minsas_mesh_shipwreck": 0.15, "sas_uhf_mesh_shipwreck": 0.1,
    "fls_120k_mesh_shipwreck": 0.2, "fls_330k_mesh_shipwreck": 0.2,
    "fls_400k_mesh_shipwreck": 0.2, "fls_750k_mesh_harbour_hull": 0.2,
    "fls_170k_ship_wake_curtain": 0.25,
}


# Seabed caps (per square metre) after the factor, for the SAS scenes whose seabeds became dense in sonar-2djs (5000 per
# square metre on the MINSAS and sas_auv scenes): the quick pages keep the thin seabeds they had (tools/gallery.py
# `_cap_seabed`, the same numbers; the mesh scenes keep their old quick seabed of 45 and 42 per square metre).
QUICK_SEABED = {
    "wreck_sas": 7.5, "minefield_sas": 9.0, "rail_objects": 4000.0, "sas_minsas_survey": 4.0,
    "sas_minsas_boulder_field": 9.0, "sas_minsas_rocky_ripples": 9.0, "sas_minsas_mesh_shipwreck": 45.0,
    "sas_uhf_mesh_shipwreck": 42.0,
}


def thinned_scene(cfg: dict, factor: float, seabed_cap: float | None = None) -> list:
    """The scene with every `density` scaled by `factor` (tools/gallery.py `_scale_density`), and `type: seafloor`
    densities then at most `seabed_cap` per square metre when one is given."""
    scene = copy.deepcopy(cfg.get("scene") or [])
    for item in scene:
        if "density" in item:
            item["density"] = float(item["density"]) * factor
            if seabed_cap is not None and item.get("type") == "seafloor":
                item["density"] = min(item["density"], float(seabed_cap))
    return scene


def view_plan(cfg: dict, quick: bool = False) -> dict:
    """What a page simulates, from a scenario's config as written (`load_scenario_config(..., expand=False)`):

    {overrides: for run_scenario, ping: the index shown, n_pings, track [N, 3] (the platform's position at every
    ping of the full run, from its platform block; no simulation), note: one sentence for the page}.

    The ping shown: the first, except for a synthetic-aperture run (mode `sas`, more than one ping), whose middle ping
    is shown (the targets lie abreast of the middle of a track; the first ping often sees none of them). That ping is
    simulated alone at its own position (the scene at time 0, which is the same scene for these static runs; for a run
    with platform `motion` the sway and heave realisation of a one-ping run, not the full run's)."""
    from ..sonar import SonarModel
    plat = cfg.get("platform") or {}
    pings = cfg.get("pings") or {}
    interval = float(pings.get("interval", 1.0))
    pos = np.asarray(plat.get("position", [0.0, 0.0, 0.0]), float)
    vel = np.asarray(plat.get("velocity", [0.0, 0.0, 0.0]), float)
    mode = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides")).config.get("mode")
    mux = len(SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides")).mux_groups)
    over: dict = {}
    if plat.get("legs") is not None:
        speed = float(plat.get("speed", np.linalg.norm(vel)))
        track, leg_of = [], []
        for li, leg in enumerate(plat["legs"]):
            h = np.radians(float(leg["heading_deg"]))
            d = np.array([np.cos(h), np.sin(h), 0.0])
            n = int(leg["pings"]) if "pings" in leg else int(np.floor(float(leg["length"]) / (speed * interval))) + 1
            for i in range(n):
                track.append(np.asarray(leg["start"], float) + d * speed * i * interval)
                leg_of.append(li)
        track = np.array(track)
        n0 = leg_of.count(0)
        k = n0 // 2
        leg = dict(plat["legs"][0], start=track[k].tolist(), pings=1)
        leg.pop("length", None)
        over["platform"] = {"legs": [leg]}
        note = f"ping {k} of {len(track)} (the middle of leg 0 of {len(plat['legs'])}), simulated alone at its position"
    elif plat.get("raster") is not None:
        r = plat["raster"]
        xs, ys = (np.arange(*[float(v) for v in r[a]]) for a in ("x", "y"))
        track = np.array([[x, y, pos[2]] for x in xs for y in ys])
        k = len(track) // 2
        sx, sy = float(r["x"][2]), float(r["y"][2])
        over["platform"] = {"raster": {"x": [track[k, 0], track[k, 0] + 0.5 * sx, sx],
                                       "y": [track[k, 1], track[k, 1] + 0.5 * sy, sy]}}
        note = f"raster position {k} of {len(track)} (the middle), simulated alone"
    else:
        from ..sonar import ping_schedule, short_range_block
        count = int(pings.get("count", 1))
        sm = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))
        pt = [t for _, t in ping_schedule(count, interval, short_range_block(sm.config))]
        track = np.array([pos + vel * t for t in pt])
        k = count // 2 if (mode == "sas" and count > 1) else 0
        over["pings"] = {"count": 1}
        if k:
            over["platform"] = {"position": track[k].tolist()}
            note = (f"ping {k} of {count} (the middle of the track), simulated alone at its position"
                    + ("; the sway and heave are a one-ping draw, not the full run's" if plat.get("motion") else ""))
        else:
            note = f"ping 0 of {count}" + ("" if count > 1 else " (the only ping)")
    if mux > 1:
        note += f"; the array is read in {mux} multiplexed halves, one a ping: this ping holds one"
    if quick and cfg.get("name") in QUICK_DENSITY:
        f = QUICK_DENSITY[cfg["name"]]
        over["scene"] = thinned_scene(cfg, f, QUICK_SEABED.get(cfg["name"]))
        note += f"; scene densities x {f:g} for a CPU (as tools/gallery.py --quick)"
    return {"overrides": over, "ping": int(k), "n_pings": len(track), "track": np.asarray(track, float),
            "note": note, "mode": mode}
