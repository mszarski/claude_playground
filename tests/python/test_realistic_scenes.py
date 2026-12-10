"""Every mode has a realistic scenario that simulates and images end to end.

These run `tools/gallery.py` in its quick mode (thinned scenes, fewer pings, same
geometry and processing) and check that each object shows where it should. The full-size
scenes run on a GPU through the same tool; their figures are in docs/figures and their
numbers in docs/SCENARIOS.md.
"""

import importlib.util
import pathlib

import numpy as np
import pytest

import gpusonar as gs
from gpusonar.config import load_scenario_config
from gpusonar.sim import find_bellhop

pytest.importorskip("matplotlib", reason="the gallery tool draws its figures with matplotlib")
_spec = importlib.util.spec_from_file_location(
    "gallery", pathlib.Path(__file__).resolve().parents[2] / "tools" / "gallery.py")
gallery = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gallery)

HOST = gs.core.Backend.Host


def quick(name, pings=None):
    cfg = load_scenario_config(name)
    if name in gallery.QUICK:
        gallery.QUICK[name](cfg)
    if pings:
        cfg["pings"]["count"] = pings
    out = gallery.RUNNERS[name](name, cfg, HOST, True)
    gallery.plt.close(out[0])
    return out[1]


def test_every_mode_has_a_realistic_scenario():
    modes = {name: load_scenario_config(name)["sonar"] for name in gallery.RUNNERS}
    # Since sonar-v3at the FLS scenes run each 2-D FLS sonar's Mills cross (fls_*_cross: the same receive line, whose
    # default beam makes the same records); the receive line's sonar is what is counted here.
    assert {"fls_120k_cross", "fls_170k_cross", "fls_330k_cross", "fls_300k_cross", "fls_750k_cross"} <= set(modes.values())
    sonars = {s.removesuffix("_cross") for s in modes.values()}
    assert {"l12_5d", "p4_2v", "fls_300k", "fls_750k"} <= sonars            # forward-looking, phases 1 to 4
    assert {"fls_120k", "fls_170k", "fls_330k", "sas_minsas120", "flank_array"} <= sonars   # the owner's designs
    assert {"sas_rail", "subbottom"} <= sonars                              # rail SAS, 3D (AUV SAS is sas_minsas120 above)
    assert {"flank_32", "flank_8"} <= sonars                               # long-range arrays
    for name in gallery.RUNNERS:
        scene = load_scenario_config(name)["scene"]
        if name.startswith("flank") and name != "flank_patrol":
            continue                                                        # a point target in reverberation and noise
        assert len(scene) >= 2 and {item["type"] for item in scene} - {"points"} or name == "flank_patrol", name


def test_pool_phase_1():
    m = quick("pool_fls_l12_5d")
    lv = m["object_over_median_db"]
    assert lv["cinder_block"] > 30 and lv["pipe"] > 35 and lv["far_wall"] > 20
    assert lv["wire_1m"] > 50 and lv["wire_2m"] > 40
    assert lv["rope"] < 10                                   # the soft target is barely there
    assert 0.25 < m["hidden_fraction"] < 0.6                 # back faces and what the block and pipe shadow


def test_pool_phase_2():
    lv = quick("pool_fls_p4_2v")["object_over_median_db"]
    assert lv["far_wall"] > 35
    assert min(lv[f"step_{i}"] for i in (1, 2, 3)) > 25
    assert min(v for k, v in lv.items() if k.startswith("ladder")) > 40
    assert min(v for k, v in lv.items() if k.startswith("float")) > 35


def test_seafloor_objects_and_harbour():
    lv = quick("seafloor_objects_fls")["object_over_median_db"]
    assert lv["sphere"] > 35 and lv["box"] > 35 and lv["rocks"] > lv["seafloor"]
    m = quick("harbour_fls_750k")
    lv = m["object_over_median_db"]
    # Re-pinned (sonar-lhd7, owner 2026-12-08 "dont keep shadows dark"): with the receiver self-noise the image median of
    # this sparse floor is the noise, about 10 dB higher, so every object reads about 10 dB less over it (measured:
    # pilings 43.4 to 47.4, quay 45.7, block 28.8; before: > 50, > 50, > 35). The objects' echoes are unchanged and the
    # deployment file still detects all six pilings, the block and the quay (test_fls_deploy.py).
    assert min(lv[f"piling_{i}"] for i in range(1, 7)) > 40
    assert lv["quay_wall"] > 40 and lv["mooring_block"] > 25
    assert lv["seafloor"] < lv["quay_wall"] - 10
    assert m["hidden_fraction"] > 0.1                        # shadows behind pilings, block and rocks


def test_rail_sas_over_a_floor_with_objects():
    m = quick("rail_objects")
    lv = m["object_over_median_db"]
    # Re-pinned (sonar-2djs, owner-approved): the receiver's self-noise (Mellen 1952 F/eta, general figure) raises the
    # thinned image's median, which is noise on this sparse quick floor, by 7.7 dB; every object moved by the same
    # 7.7 dB (pipe 37.8 -> 30.0, brick 34.3 -> 26.6, ball 30.8 -> 23.1, pebbles 32.2 -> 24.5; the floor 35.1 -> 27.4), so
    # the pins (were 30, 28, 25, 25) moved by 8 dB with their margins kept. Objects over the floor did not move.
    assert lv["pipe"] > 22 and lv["brick"] > 20 and lv["ball"] > 17 and lv["pebbles"] > 17
    assert lv["pipe"] - lv["floor"] > -1.0                  # 2.7 dB over the floor before and after


@pytest.mark.skipif(not gs.core.HAVE_MOTION, reason="built without Ceres")
@pytest.mark.parametrize("name", ["wreck_sas", "minefield_sas"])
def test_sas_scenes_with_unknown_motion(name):
    m = quick(name)
    assert m["sway_error_rms_wavelengths"] < 0.2 and m["heave_error_rms_wavelengths"] < 0.25
    s = m["sharpness"]
    est, nav, true = s["Estimated motion"], s["Navigation only"], s["True motion"]
    assert est > 0.8 * true
    # Navigation alone loses focus, and the estimate wins back most of it. (Until sonar-7r7 this read
    # est > 2 nav; with the seabed widened, minefield_sas draws a motion whose true-motion image is
    # itself only 1.91 times the navigation-only one, 241.7 against 126.6, so no estimate can pass it.)
    assert nav < 0.6 * true
    assert est - nav > 0.8 * (true - nav)


def test_buried_objects_volume():
    m = quick("buried_objects")
    cyl, sph = m["cylinder_top_depth_m"], m["sphere_top_depth_m"]
    assert sph["refraction_on"] == pytest.approx(0.14, abs=0.02)
    assert 0.24 <= cyl["refraction_on"] <= 0.31              # between its top and its axis
    assert cyl["refraction_off"] < cyl["refraction_on"]      # without refraction it images too shallow
    assert m["cylinder_over_clutter_db"] > 12


@pytest.mark.skipif(find_bellhop() is None, reason="Bellhop not installed (GPUSONAR_BELLHOP)")
def test_flank_patrol_detects_and_tracks():
    m = quick("flank_patrol")
    sub, wreck = m["targets"]["submarine"], m["targets"]["wreck"]
    assert sub["tracked"] and sub["position_error_m"] < 60
    assert sub["track_velocity"][0] == pytest.approx(3.0, abs=1.0)
    assert abs(sub["track_velocity"][1]) < 1.0
    assert wreck["tracked"] and np.hypot(*wreck["track_velocity"]) < 0.6     # it does not move
    assert max(m["detections_per_ping"]) <= 6                               # no flood of false alarms
    # Classified and scored as the other world-frame scenes (sonar-a98: the tracker's (x, y) seen as (y, x)).
    cls = m["classification"]["targets"]
    assert cls["submarine"]["kind"] == "mover" and cls["wreck"]["kind"] == "static"
    # sonar-80b: the -3 dB small vehicle is below this detector's 12 dB cut, as the scene is written (not a defect of
    # placement, chain or scoring). It is bottom-reverberation-limited: in the quick settings (8 arrivals) its 4 m cell
    # is about 10 dB over the background, at full size (32 arrivals, which add reverberation more than echo) about 4 dB.
    # Pinned so that a change that makes it detected is noticed and documented.
    assert not m["targets"]["small_vehicle"]["tracked"]


# --- the owner's designs: moving ownship, world-fixed boundaries -----------------------------

def test_fls_120k_transit_tracks_static_and_moving_targets_from_a_moving_auv():
    m = quick("fls_120k_transit")
    t = m["targets"]
    assert t["boat_under_way"]["tracked"] and t["boat_under_way"]["track_speed_m_s"] == pytest.approx(4.0, abs=1.0)
    assert t["boat_under_way"]["track_velocity_xy"][1] < -2.5                # crossing to port
    for name, limit in (("boat_at_anchor", 0.6), ("mooring_buoy", 0.6), ("pinnacle", 1.2)):
        assert t[name]["tracked"], name
        assert t[name]["track_speed_m_s"] < limit, name                       # fixed in the world, though ownship moves
    # change D (the scene takes the sound speed of its 12 deg C water, 1496.8 m/s, not a typed 1500): 10, 11, 10, 13
    # detections on the four pings; at 1500 m/s 12, 11, 10, 12 (the limit was 12).
    # Package revdop (2026-11-27), the reverberation's per-frequency Doppler (the new default): 11, 9, 9, 15 (the limit
    # was 13). The pulse is time-scaled now, so the reverberation is a new realisation (relative rms change 0.41 of the
    # same seed's), at the same level (0.01 dB); the count scatters with the realisation: under the old law seed 1 gives
    # 11, 13, 6, 14, and under the new 12, 12, 8, 15. The bound is the new measured maximum; it is not a statement that
    # the clutter grew.
    assert max(m["detections_per_ping"]) <= 15


@pytest.mark.parametrize("name", ["fls_170k_transit", "fls_330k_transit"])
def test_high_frequency_fls_sees_the_surface_targets_in_its_tilted_beam(name):
    m = quick(name)
    t = m["targets"]
    assert t["boat_under_way"]["tracked"] and t["boat_under_way"]["track_speed_m_s"] == pytest.approx(4.0, abs=1.2)
    assert t["mooring_buoy"]["tracked"] and t["mooring_buoy"]["track_speed_m_s"] < 0.6
    assert not t["pinnacle"]["tracked"]                                      # the seabed is below the 5 degree beam


def test_sas_survey_images_the_seabed_from_both_sides():
    m = quick("sas_minsas_survey")
    one, two = m["legs"]["leg_1"], m["legs"]["leg_2"]
    assert one["sonar_side"] != two["sonar_side"]
    for leg in (one, two):
        assert leg["covered_fraction"] > 0.4
        assert leg["far_strip_over_near_strip_db"] < -10.0                   # the wreck's shadow falls away from the sonar
        lv = leg["object_over_median_db"]
        assert lv["wreck_hull"] > 20 and lv["calibration_cube"] > 15 and lv["cable"] > 15


@pytest.mark.skipif(find_bellhop() is None, reason="Bellhop not installed (GPUSONAR_BELLHOP)")
def test_flank_array_tracks_a_distant_mover_and_gains_with_size():
    m = quick("flank_far_mover")
    ship = m["targets"]["ship"]
    assert ship["tracked"] and ship["position_error_m"] < 200.0
    assert ship["track_velocity_xy"][0] < -2.0                               # moving towards -x
    gain = m["peak_over_median_db_by_hydrophone_count"]
    assert gain["8"] < gain["16"] < gain["32"]
    assert gain["32"] - gain["8"] == pytest.approx(6.0, abs=2.5)             # 10 log10(4)


# --- more examples: realistic boats, clutter, waves, rocks, other oceans -----------------------

def test_fls_over_a_cluttered_seabed_still_tracks_the_boats():
    m = quick("fls_120k_cluttered_seabed")
    t = m["targets"]
    assert set(t) == {"boat_under_way", "boat_at_anchor"}                    # areas of seabed are not targets
    assert t["boat_under_way"]["tracked"] and t["boat_under_way"]["position_error_m"] < 4.0
    assert t["boat_under_way"]["track_velocity_xy"][1] < -2.5                # crossing to port at 5 m/s
    assert t["boat_at_anchor"]["tracked"]
    # Boulders, debris and the pipeline are real echoes: many detections and tracks that are not boats.
    assert min(m["detections_per_ping"]) > 20 and m["confirmed_tracks"] > 10


def test_fls_cluttered_seabed_anchored_boat_reads_still_over_seeds():
    """RELAXED with the owner's approval (2026-12-09, sonar-lhd7): the anchored boat's track speed was held under 1.2 m/s
    on one seed (in the test above). The track speed of this 9 m anchored hull jitters by about +-0.5 m/s with any small
    change of the run: measured (quick form, seeds 61 to 65), 0.86 / 0.83 / 0.30 / 0.20 / 0.37 m/s without receiver
    self-noise and 1.34 / 0.51 / 0.28 / 0.10 / 0.37 with the flat 36 dB self-noise (mean 0.51 against 0.52: the
    self-noise does not bias it; the scene is reverberation-limited, the boat's cell SNR moves by under 0.4 dB). So the
    criterion is over five seeds: the mean under the old 1.2 m/s limit and no seed above 2.0 m/s (the cap ours). The
    boat under way reads 0.2 m/s on seed 63 with and without self-noise: a track on the wrong cluster, not the same
    jitter, so its single-seed test (seed 61, above) is left as it was."""
    speeds = []
    for k in range(5):
        cfg = load_scenario_config("fls_120k_cluttered_seabed")
        gallery.QUICK["fls_120k_cluttered_seabed"](cfg)
        cfg["seed"] = int(cfg["seed"]) + k
        fig, m = gallery.RUNNERS["fls_120k_cluttered_seabed"]("fls_120k_cluttered_seabed", cfg, HOST, True)[:2]
        gallery.plt.close(fig)
        a = m["targets"]["boat_at_anchor"]
        assert a["tracked"], k
        speeds.append(float(a["track_speed_m_s"]))
    print("anchored boat track speed by seed:", [round(s, 2) for s in speeds])
    assert float(np.mean(speeds)) < 1.2 and max(speeds) < 2.0


def test_fls_170k_separates_closing_crossing_and_anchored_boats():
    t = quick("fls_170k_traffic")["targets"]
    assert t["boat_closing"]["tracked"] and t["boat_closing"]["track_velocity_xy"][0] < -4.5
    assert t["boat_crossing"]["tracked"] and t["boat_crossing"]["track_velocity_xy"][1] > 3.0
    # 0.10 m/s before D-102 (source levels RMS: 3 dB more echo) and D-103 (baseband noise with its spectrum and coherence);
    # 1.9 m/s with either of them, and with both. The hull is two clusters 4.2 m apart (two detections, two tracks) joined by
    # weak cells; with a little more echo over the noise those cells cross the CFAR threshold on the second of the four pings,
    # the two clusters are ONE detection at their centroid there, one track takes it, the other coasts, and on the next ping
    # the tracks have each other's cluster: 4.2 m in 2.25 s. Not sidelobes or multipath: a merged detection and a
    # nearest-neighbour association on four pings. The full scene (tools/gallery.py, eight pings) gives 0.18 m/s (0.16 before).
    # Merging the detections within what the tracker resolves, as the chain does (D-95), cures this scene (next test) and
    # is measured to harm others (tools/gallery.py, FLS_MERGE): it is off, and the limit stays.
    assert t["boat_at_anchor"]["tracked"] and t["boat_at_anchor"]["track_speed_m_s"] < 2.5


@pytest.mark.xfail(strict=True, reason="fls_170k_traffic awaits owner decision on docs/tasks/hull_pending/traffic_scene.diff before enabling self_noise (sonar-lhd7 / sonar-ba7d)")
def test_fls_170k_closing_boat_is_held_on_five_seeds_with_receiver_self_noise():
    """sonar-lhd7 (the owner's approval 2026-12-09): with the flat 36 dB receiver self-noise the closing boat at about
    400 m, a Lambert hull seen bow-on, was lost on one seed in five (seed 65). The scene's boats now carry one specular
    hull highlight each (an aspect table, ours, unconfirmed: the scene header). Held: tracked and closing on all five
    seeds 63 to 67, quick form, with the self-noise on (the scene's receiver)."""
    for k in range(5):
        cfg = load_scenario_config("fls_170k_traffic")
        gallery.QUICK["fls_170k_traffic"](cfg)
        assert cfg["receiver"].get("self_noise") is True
        cfg["seed"] = int(cfg["seed"]) + k
        fig, m = gallery.RUNNERS["fls_170k_traffic"]("fls_170k_traffic", cfg, HOST, True)[:2]
        gallery.plt.close(fig)
        c = m["targets"]["boat_closing"]
        assert c["tracked"] and c["track_velocity_xy"][0] < -4.5, k


def test_fls_170k_false_movers_stay_rare_over_seeds():
    """A guard on the rate, not one draw (sonar-4pon). The full-size gallery's one false mover on this scene (D-251's
    regeneration; 0 before) is a track on the crossing boat's still wake: the wake is many fixed bubble highlights,
    and a track that takes one cluster on some pings and another 5 to 20 m along the wake on others fits a line at 1 to
    4 m/s, just past the mover rule's significance (1.1 to 3.1 times its need). Measured at full size on a CPU, seeds
    63 to 70: 5 such false movers in 8 runs with the per-frequency reverberation Doppler, 3 in 8 with `doppler:
    centre`, no seed lower under the new law and two higher; every one on the wake. So the rate was not zero before
    and is not shown to have changed; one run shows a draw.
    This thinned four-ping form, seeds 63 to 70 (CPU, both laws alike on every seed): 1 false mover in 8 runs (seed 64:
    the anchored boat a mover), none on the other seeds. Held here over the first three (measured: 1) at two, and the
    closing boat a mover on each (it is on all eight)."""
    total = 0
    for k in range(3):
        cfg = load_scenario_config("fls_170k_traffic")
        gallery.QUICK["fls_170k_traffic"](cfg)
        cfg["seed"] = int(cfg["seed"]) + k
        fig, m = gallery.RUNNERS["fls_170k_traffic"]("fls_170k_traffic", cfg, HOST, True)[:2]
        gallery.plt.close(fig)
        c = m["classification"]
        assert c["targets"]["boat_closing"]["kind"] == "mover", k
        total += c["movers_not_on_a_moving_object"]
    assert total <= 2


def test_merging_fls_detections_as_the_chain_does_holds_the_anchored_boat_still(monkeypatch):
    """The fix proposed for the swap above, behind `gallery.FLS_MERGE`: flagged cells within the tracker's range sigma
    (1.5 m: three 0.48 m cells and the next) and half the beam's half-power width (0.73 degrees, from the chain's own
    plan for this array) are one detection, grouped by the multiscale detector's own rule (`detect.group_flagged`). The
    hull is then one detection on every ping, one track, and reads 0.29 m/s where it read 1.92 m/s. The limit is the
    0.6 m/s the test had before D-102."""
    monkeypatch.setattr(gallery, "FLS_MERGE", True)
    m = quick("fls_170k_traffic")
    t = m["targets"]
    assert t["boat_at_anchor"]["tracked"] and t["boat_at_anchor"]["track_speed_m_s"] < 0.6
    assert t["boat_closing"]["tracked"] and t["boat_closing"]["track_velocity_xy"][0] < -4.5
    # The crossing boat does 0.35, 3.98 m/s. With each track taking its nearest detection in turn (the rule before D-141)
    # its track here read 21.4 m/s across, which the old limit (> 3.0) let pass; most probable pairs first: 3.7 m/s.
    assert t["boat_crossing"]["tracked"] and 3.0 < t["boat_crossing"]["track_velocity_xy"][1] < 5.0
    # 6 confirmed tracks since D-141 (4 before); which objects the two more are on has not been examined.
    assert max(m["detections_per_ping"]) <= 6 and m["confirmed_tracks"] <= 6         # 9 to 15 detections and 10 tracks without


@pytest.mark.skipif(find_bellhop() is None, reason="Bellhop not installed (GPUSONAR_BELLHOP)")
def test_flank_long_range_design_holds_a_ship_at_12_km():
    m = quick("flank_12km")
    ship = m["targets"]["ship"]
    assert ship["tracked"] and ship["position_error_m"] < 150.0
    assert ship["track_velocity_xy"][0] < -2.0
    gain = m["peak_over_median_db_by_hydrophone_count"]
    assert gain["8"] < gain["16"] < gain["32"] and gain["32"] > 18.0


@pytest.mark.skipif(find_bellhop() is None, reason="Bellhop not installed (GPUSONAR_BELLHOP)")
def test_the_ocean_decides_what_the_flank_array_sees():
    # Same sonar, same ship. Winter water over sand at 8 km: tracked. Summer thermocline over
    # mud at 4 km, half the range: the downward-bent sound is absorbed by the bottom and the
    # ship near the surface is not detected.
    winter, summer = quick("flank_env_winter_sand_200m"), quick("flank_env_summer_mud_60m")
    assert winter["targets"]["ship"]["tracked"] and winter["targets"]["ship"]["position_error_m"] < 150.0
    assert not summer["targets"]["ship"]["tracked"]
    assert (winter["peak_over_median_db_by_hydrophone_count"]["32"]
            - summer["peak_over_median_db_by_hydrophone_count"]["32"]) > 10.0


@pytest.mark.parametrize("name, rocks, floor", [("sas_minsas_boulder_field", ["boulders"], "sand"),
                                                ("sas_minsas_rocky_ripples", ["outcrop", "stones", "cable"], "rippled_sand")])
def test_minsas_images_rocks_above_the_seabed(name, rocks, floor):
    leg = quick(name)["legs"]["leg_1"]
    assert leg["covered_fraction"] > 0.6
    lv = leg["object_over_median_db"]
    for label in rocks:
        assert lv[label] > lv[floor] + 4.0, label


# --- classification of the tracks ------------------------------------------------------------

# Four pings, as in the thinned runs above, are too few to call anything a mover with
# confidence (the classifier asks for 13 sigma at four points), so these use more.

# The thinned scenes have fewer scatterers on each hull, so a track's centroid wanders more than
# at full size and the classes are less clean; only what holds at this size is asserted here.
# The full-size classes are in docs/figures/gallery.json and checked by the last test below.

def test_transit_tracks_are_classified_mover_or_static():
    c = quick("fls_120k_transit", pings=8)["classification"]
    assert c["targets"]["boat_under_way"]["kind"] == "mover"
    assert c["targets"]["boat_under_way"]["speed_m_s"] == pytest.approx(4.0, abs=0.6)
    assert c["targets"]["mooring_buoy"]["kind"] == "static"


def test_four_pings_are_not_enough_to_call_a_mover():
    c = quick("fls_120k_transit")["classification"]
    assert c["targets"]["boat_under_way"]["kind"] == "uncertain" and c["counts"]["mover"] == 0
    assert c["targets"]["mooring_buoy"]["kind"] == "static"


def test_clutter_tracks_are_mostly_not_called_movers():
    m = quick("fls_120k_cluttered_seabed", pings=8)
    c = m["classification"]
    # Change D (the scene takes the sound speed of its 12 deg C water, 1496.8 m/s, not a typed 1500). In this thinned
    # scene of eight pings the two boats' tracks came out differently, and WORSE: the anchored boat is `uncertain` at
    # 0.31 +- 0.12 m/s (at 1500 m/s: `static` at 0.32 +- 0.10) and the boat under way is `uncertain` at 2.1 m/s (at
    # 1500 m/s: `line` at 5.5 m/s; it does 5.0). 58 confirmed tracks against 65, 6 movers against 8. What is
    # asserted is what is measured now: neither boat is classed, and the anchored one is not called a mover.
    # Since D-141 (most probable track-detection pairs first) the boat under way is a `mover` at 5.5 m/s (was `uncertain`
    # at 2.1), movers that are not a boat 6 become 1, static tracks 14 become 29; the anchored boat is unchanged.
    # Since D-155 a true object is scored by the nearest track of an established kind within the gate (else the nearest
    # of any kind): the anchored boat is scored by a `static` track 2.4 m from it (0.11 m/s, 22.7 dB), not the `uncertain`
    # one 1.3 m from it (0.31 m/s, 15.1 dB) that was scored before. The classes themselves are unchanged.
    assert c["targets"]["boat_at_anchor"]["kind"] == "static" and c["targets"]["boat_at_anchor"]["speed_m_s"] < 0.6
    # ... and that static track is the one 2.4 m from the boat, not any static track within the 15 m gate (margin 1 m:
    # the thinned scene's centroids wander by about that). metrics["targets"] reports the same track (score_tracks).
    assert m["targets"]["boat_at_anchor"]["position_error_m"] < 3.4
    assert c["targets"]["boat_under_way"]["kind"] == "mover"
    assert c["targets"]["boat_under_way"]["speed_m_s"] == pytest.approx(5.0, rel=0.2)
    assert c["counts"]["mover"] <= 0.2 * m["confirmed_tracks"]              # the seabed's tracks are static, line or uncertain
    assert c["counts"]["static"] + c["counts"]["line"] >= 0.4 * m["confirmed_tracks"]


def test_cluttered_classes_do_not_turn_on_the_sound_speed():
    """Issue sonar-9z8: at 1500 m/s the same thinned eight-ping scene as above gives the same classes. Before D-141 the
    0.2 % change of sound speed decided them: it re-draws every hull's interference (two scatterers 3 m apart in range
    change their relative two-way phase by 2 f d (1/c1 - 1/c2) = 1.0 cycle at 120 kHz), and in list-order association a
    track in the wake took the hull's detections (the scored track 20.9 m from the boat's centre at its first ping,
    0.1 m at its seventh, 1.9 m/s, `uncertain`; at 1500 m/s the hull kept its own track, 8 of 8 hits). Measured since
    (CPU, seeds 61-67): both boats right at both speeds on every seed, the boat under way 4.7 to 5.5 m/s (true 5.0)."""
    cfg = load_scenario_config("fls_120k_cluttered_seabed",
                               overrides={"environment": {"sound_speed_m_s": 1500.0,
                                                          "overrides": {"sound_speed_m_s": "sonar-9z8: a 0.2 % change"}}})
    assert cfg["environment"]["sound_speed"] == 1500.0
    gallery.QUICK["fls_120k_cluttered_seabed"](cfg)
    cfg["pings"]["count"] = 8
    fig, m = gallery.RUNNERS["fls_120k_cluttered_seabed"]("fls_120k_cluttered_seabed", cfg, HOST, True)[:2]
    gallery.plt.close(fig)
    c = m["classification"]
    assert c["targets"]["boat_at_anchor"]["kind"] == "static" and c["targets"]["boat_at_anchor"]["speed_m_s"] < 0.6
    assert c["targets"]["boat_under_way"]["kind"] == "mover"
    assert c["targets"]["boat_under_way"]["speed_m_s"] == pytest.approx(5.0, rel=0.2)


@pytest.mark.skipif(find_bellhop() is None, reason="Bellhop not installed (GPUSONAR_BELLHOP)")
def test_the_distant_ship_is_a_mover_and_nothing_else_far_from_it_is():
    c = quick("flank_far_mover", pings=6)["classification"]
    assert c["targets"]["ship"]["kind"] == "mover" and c["movers_not_on_a_moving_object"] == 0


def test_documented_full_size_classes():
    """The numbers quoted in docs/SCENARIOS.md and docs/RESULTS.md, from the stored full-size run."""
    import json
    g = json.loads((pathlib.Path(__file__).resolve().parents[2] / "docs" / "figures" / "gallery.json").read_text())
    for name in ("fls_120k_transit", "fls_170k_transit", "fls_330k_transit"):
        c = g[name]["classification"]
        assert c["counts"]["mover"] == 1 and c["movers_not_on_a_moving_object"] == 0, name
        assert c["targets"]["boat_under_way"]["kind"] == "mover" and c["targets"]["mooring_buoy"]["kind"] == "static", name
    c = g["fls_120k_cluttered_seabed"]["classification"]
    # Since D-141 no track here is called a mover that is not the boat (8 before). D-141 left the boat under way classed
    # `line` (seabed tracks ahead of and astern of it in its corridor); since D-154 only tracks within 6 dB of the boat's
    # SNR count in its row (the seabed tracks are at most 18.7 dB against its 25.4), and it is a mover again at its own
    # speed (4.9 m/s; true 5.0).
    assert c["targets"]["boat_under_way"]["kind"] == "mover" and c["targets"]["boat_under_way"]["speed_m_s"] == pytest.approx(5.0, rel=0.2)
    assert c["counts"]["mover"] == 1
    assert c["targets"]["boat_at_anchor"]["kind"] == "static"
    assert c["movers_not_on_a_moving_object"] == 0 and c["counts"]["static"] + c["counts"]["line"] >= 40
    c = g["flank_far_mover"]["classification"]
    # one multipath track after the detector rework (was four), two since the sound speed follows the water
    assert c["counts"]["mover"] == 1 and c["counts"]["multipath"] >= 1 and c["targets"]["ship"]["kind"] == "mover"
    assert g["sas_minsas_speckle"]["legs"]["leg_1"]["speckle_contrast"] < 1.4


def test_speckle_scene_runs_and_reports_its_statistics():
    leg = quick("sas_minsas_speckle")["legs"]["leg_1"]
    assert leg["speckle_contrast"] > 1.0                                     # thinned to 100 per square metre: sparse
    assert set(leg["ghost"]) == {"calibration_cube", "cable"}
    assert leg["ghost"]["calibration_cube"]["object_over_bare_seabed_db"] > 10.0
