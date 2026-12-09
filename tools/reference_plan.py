#!/usr/bin/env python3
"""Generated sections of docs/DESIGN.md for the long-range array's reference design (called by tools/design_report.py):

    staged_plan()        the builds in order, what each demonstrates, what carries over, bring-up, what the platform supplies
    row_modules()        the short and the long row of 32, side by side on the face, with the 12 km point for each
    projector_options()  the projector's direct sound: numbers first, then the options and a recommended combination
    depth_and_targets()  the surface image in the budget, own depth as a lever, target classes (tools/flank_depth_planner.py)
    twelve_km()          the 12 km design point: what the system that detects there is, and what it can tell you
    parts_section()      the parts list (tools/parts_list.py)

Every number is computed here from the build specs and config files (gpusonar.buildspec), or read from
docs/design/flank_elevation_study.json, flank_elevation_bench.json, flank_range_study.json, flank_12km.json
(tools/flank_12km_study.py), docs/benchmarks/gpu_benchmark_all_l4.json, and flank_stage2.json when it exists.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))

from gpusonar import buildspec as bs  # noqa: E402
from gpusonar import elevation as el  # noqa: E402

DESIGN = ROOT / "docs" / "design"
PLAN = [  # (build, what it is for, what it demonstrates)
    ("flank_testauv_1x32", "the chain on real boards and under way (the short row: the one exception)", "capture and synchronisation of four boards, the stream, recording, bearing, range, tracks with ownship's motion taken out, the report to the vehicle"),
    ("flank_static_2x32", "the long row and stacked rows in the water for the first time", "the row module the face will carry, its beam and reach; elevation as a list of possible angles (two rows cannot tell which of several angles an echo came from), and one angle where water depth rules the others out; row calibration; eight boards synchronised between rows"),
    ("flank_static_3x32", "the recommended row arrangement, still off the vehicle", "one elevation and a depth; a passing target tracked with its depth; listening with elevations"),
    ("flank_face_1x32", "the face to start with: one long row", "the row on the vehicle with the vehicle's navigation and the projector in its place (what the direct sound does); the 12 km detection"),
    ("flank_face_2x32", "elevation on the vehicle where water is shallow against the range", "attitude at each echo's arrival; the list of possible elevation angles and the water-depth bound that reduces it to one, under way"),
    ("flank_face_3x32", "the recommended end state", "everything, at range"),
]


def _json(name):
    p = DESIGN / name
    return json.loads(p.read_text()) if p.exists() else None


def _km(v):
    return f"{v / 1e3:.1f}"


def build(name: str, **array):
    """(spec, derived numbers, expected performance) of a shipped build, optionally with array fields changed."""
    spec = bs.load(name)
    if array:
        spec = copy.deepcopy(spec)
        spec["array"].update(array)
    d = bs.derive(spec)
    return spec, d, bs.performance(d)


def map_snr(perf, target, r=12000.0):
    """One row's SNR at range r for `ship` or `small` plus what the build's rows are worth at its detector, dB: the SNR one
    row would need to do as well. For the bearing bound only; margins are `margin` (one row's SNR over the detector's need)."""
    return perf["row_snr_db"][target][str(r)] + perf["rows_detection_gain_db"]


def row_snr(perf, target, r=12000.0):
    return perf["row_snr_db"][target][str(r)]


def margin(perf, target, r=12000.0):
    """One row's SNR at range r over what the build's detector needs for its design detection probability (buildspec.detection), dB."""
    return perf["margin_db"][target][str(r)]


def pd_of(perf, target, r=12000.0):
    return perf["detection_probability"][target][str(r)]


def need_text(perf) -> str:
    """'15.6 dB of one row's SNR for a detection probability of 0.5 (17.3 dB for 0.9)' for a build."""
    det = perf["detection"]
    return (f"{det['threshold_db']:.1f} dB of one row's SNR for a detection probability of {det['probability']:g} on one ping "
            f"({det['threshold_high_db']:.1f} dB for {det['probability_high']:g})")


def bearing_sigma_deg(d, perf, target, r=12000.0):
    """Cramer-Rao bound on bearing at broadside for one row at the SNR of the map (the same bound as elevation's, along the row)."""
    n = d["per_row"][0]
    x = (np.arange(n) - (n - 1) / 2.0) * d["pitch_m"]
    snr = 10.0 ** (min(map_snr(perf, target, r), 40.0) / 10.0)
    return float(np.degrees(el.sin_elevation_sigma(x, snr / n, d["band_hz"][0], d["band_hz"][1], d["sound_speed"])))


def elevation_sigma_deg(d, perf, target, r=12000.0):
    n = d["per_row"][0]
    snr = perf["row_snr_db"][target][str(r)]
    return float(np.degrees(el.sin_elevation_sigma(np.repeat(d["elevation"]["heights_m"], n), 10.0 ** (min(snr, 40.0) / 10.0) / n, d["band_hz"][0], d["band_hz"][1], d["sound_speed"])))


def staged_plan() -> list:
    L = ["### The staged plan in one place\n"]
    L.append("Six builds, one software path, one spec file each (`configs/builds/`); the sonar and deployment files of each are generated from its spec\n"
             "(`tools/build_from_spec.py`; `REFERENCE_DESIGN.md` is the guide). The owner: \"Keep at 32, can start with a smaller array in the 7m zone. Probably makes sense to keep the one\n"
             "design for auv and static right? Except for elevation.\" and then: \"Yes treat auv special case and have static array the longer row.\" So: **32 hydrophones a row is fixed; the 7 m is a zone the\n"
             "rows stay inside, not a length to fill; ONE row design, the long module, serves the static array and the face; the test AUV's short row exists only because of that vehicle's span; and the face\n"
             "\"can start with a smaller array\" by carrying fewer rows of the same module: one, then two, then three.**\n")
    L.append("| Build | Rows × module | For | Beam | Reach, ship / small (km) | Elevation at 20 dB | Boards | Direct sound over full scale |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
    rows = {}
    for name, why, _ in PLAN:
        spec, d, perf = build(name)
        rows[name] = (spec, d, perf)
        e = perf.get("elevation")
        L.append(f"| `{name}` | {d['rows']} × `{spec['array'].get('module', '—')}` | {why} | {perf['beamwidth_deg']:.1f}° | {_km(perf['reach_ship_m'])} / {_km(perf['reach_small_m'])} | "
                 + (f"{e['sigma_deg']['20.0']:.2f}°" + (" (one of several possible angles: see below)" if d["rows"] == 2 else "") if e else "none") + f" | {d['n_boards']} | {d['direct']['over_full_scale_db']:+.0f} dB |")
    L.append("\n(Two rows: " + possible_angles(rows["flank_face_2x32"][1]) + ".)")
    L.append("\n(Reach: noise-limited, the link budget of Sec. 5, " f"{rows['flank_face_3x32'][1]['source_level_db']:g} dB source level in every file: **no projector is chosen for any build**. "
             f"The static builds use a {rows['flank_static_3x32'][1]['pulse_s']:g} s pulse for short-range trials and the face {rows['flank_face_3x32'][1]['pulse_s']:g} s: that, not the row, is the difference in their reach.)\n")
    L.append("**What each build demonstrates, and what it cannot.**\n")
    for name, _, shows in PLAN:
        L.append(f"- `{name}`: {shows}.")
    auv, face = rows["flank_testauv_1x32"][1], rows["flank_face_3x32"][1]
    L.append(f"\n**What carries over.** The boards and their count per row ({auv['boards_per_row'][0] if auv['boards_per_row'] else auv['n_boards']} of {auv['inputs_per_board']} inputs), the synchronisation scheme, the stream and record formats, the software and its\n"
             "settings, the report, and from the static array on the row module itself with its harness. What changes between builds is in the spec and nowhere else: the number of rows and their heights,\n"
             f"the platform (pose typed in or from navigation), the pulse ({auv['pulse_s']:g} s on the short-range builds, {face['pulse_s']:g} s on the face), the projector's place, the receive window\n"
             f"({auv['window_m'][0]:g}–{auv['window_m'][1]:g} m against {face['window_m'][0]:g}–{face['window_m'][1]:g} m: each sonar file now states its own).\n")
    L.append("**Bring-up, every build** (the generator writes the list for a build, with its numbers, into `BUILD.md`): simulated self-tests → the rehearsal sent as board blocks over UDP → boards on the bench\n"
             "(stream, channel map, synchronisation residual against the build's tolerance) → projector at low level in water (clipping and recovery of the nearest inputs) → a known target (range, bearing,\n"
             "SNR against the budget) → with rows: each row alone, row offsets from a source at known depths, depth against truth level and tilted → every measured value back into the spec.\n")
    L.append("**What the platform must supply.**\n\n| | Test AUV | Static frame | Face |\n| --- | --- | --- | --- |\n"
             "| Pose and attitude | navigation datagrams (unit not named) | a typed-in pose, assumed plumb to 1° (a placeholder), or a tilt and compass sensor | SPRINT-Nav (the owner); accuracy, rate and time stamp from its datasheet — to be supplied |\n"
             "| Sound speed at the array | in the datagram or typed | measured once, typed | in the datagram (the owner: the AUV measures it) |\n"
             "| Water depth | not needed for one row | typed (two rows need it to choose among their possible elevation angles) | in the datagram, to about 5 m (assumed) |\n"
             f"| Mounting | 3 m of hull (2–3 m by the owner's words) | a frame {rows['flank_static_3x32'][1]['platform']['span_m']:g} m × {rows['flank_static_3x32'][1]['platform']['height_m']:g} m (the long row plus margins: parameters) | 7 m of the 9 m × 2 m face, rows 1.5 m apart |\n"
             "| Power, network, storage | to be supplied: see the parts list | the same, down a cable or in a housing | the same |\n")
    L.append("**Expected accuracy, plainly.** Bearing and range are the row's: a beam of the width in the table and a range cell of "
             f"{rows['flank_face_3x32'][2]['range_resolution_m']:.3f} m before windowing. Elevation is bought with the rows' separation and SNR. Depth is elevation times range, and beyond a few hundred metres\n"
             "it is limited by the sound-speed profile nobody will have, not by the array (table in *The 12 km design point*). In a shallow channel a bounce arriving inside the pulse's range sidelobes\n"
             "pulls the elevation by tenths of a degree, and **no reported sigma contains that**.\n")
    return L


def row_modules() -> list:
    S = _json("flank_elevation_study.json")
    mods = bs.modules()
    L = ["### Row modules: one row design, and the test AUV's exception\n"]
    L.append("A row module is a named row: its hydrophones at one spacing, their harness, its boards. A build names its module and says how many are stacked (`array.module`, `array.rows`,\n"
             f"`array.heights_m`). {len(mods)} are shipped (`configs/builds/modules/`); the owner's decision: \"treat auv special case and have static array the longer row\""
             + ("; `long_3p6m` is the row of the 3 x 40 candidates only (docs/tasks/FACE_3X40_STUDY.md)" if "long_3p6m" in mods else "") + ".\n")
    L.append("| Module | Hydrophones, spacing | Length | Used by | Spacing in wavelengths at the band centre |\n| --- | --- | --- | --- | --- |")
    lam = 1500.0 / 5000.0
    for name, m in mods.items():
        a = m["array"]
        users = [n for n in bs.shipped() if (bs.load_yaml(bs.config_dir() / "builds" / f"{n}.yaml").get("array") or {}).get("module") == name]
        L.append(f"| `{name}` | {a['count']} at {a['pitch_m'] * 100:g} cm | {(a['count'] - 1) * a['pitch_m']:.2f} m | " + ", ".join(f"`{u}`" for u in users) + f" | {a['pitch_m'] / lam:.2f} |")
    L.append("\n**Why the test AUV's prototype reaches less: the short row against the long one**, each as one row with the face's projector and pulse, and the long row stacked (noise-limited; \"needed\" is what the build's own detector needs of one row's SNR "
             f"for a detection probability of {bs.DESIGN_DETECTION_PROBABILITY:g} on one ping, `buildspec.detection`; Pd is the probability at the SNR the budget gives):\n")
    L.append("| Row | Beam | Row's gain against sea noise | Rows at the detector | Reach, ship / small (km) | One row's SNR at 12 km, ship | Needed | Margin at 12 km | Pd on one ping | Source level for a margin of 0 dB at 12 km | or pulse at the shipped source level |\n"
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    out = {}
    cases = (("1 × short (the test AUV's row)", build("flank_face_1x32", pitch_m=mods["testauv_short"]["array"]["pitch_m"])), ("1 × long", build("flank_face_1x32")),
             ("2 × long", build("flank_face_2x32")), ("3 × long", build("flank_face_3x32")))
    for label, (spec, d, perf) in cases:
        snr, m = row_snr(perf, "ship"), margin(perf, "ship")
        out[label] = (d, perf, snr)
        gap = max(-m, 0.0)
        L.append(f"| {label} | {perf['beamwidth_deg']:.1f}° | {perf['gain_isotropic_noise_db']:.1f} dB | " + (f"+{perf['rows_detection_gain_db']:.1f} dB" if d["rows"] > 1 else "—") + f" | {_km(perf['reach_ship_m'])} / {_km(perf['reach_small_m'])} | "
                 f"{snr:.1f} dB | {perf['detection']['threshold_db']:.1f} dB | {m:+.1f} dB | {pd_of(perf, 'ship'):.2f} | {d['source_level_db'] + gap:.0f} dB" + (" (as shipped)" if not gap else "") + f" | {d['pulse_s'] * 10.0 ** (gap / 10.0):.1f} s |")
    (ds, ps, snr_s), (dl, pl, snr_l) = out["1 × short (the test AUV's row)"], out["1 × long"]
    L.append(f"\n- **Closer than half a wavelength the hydrophones share the sea's noise.** 32 at {ds['pitch_m'] * 100:g} cm gain {ps['gain_isotropic_noise_db']:.1f} dB against sea noise, not the {ps['gain_uncorrelated_noise_db']:.1f} dB\n"
             f"  that 32 give at half a wavelength; against the boards' own noise they still gain {ps['gain_uncorrelated_noise_db']:.1f} dB. The beam is {ps['beamwidth_deg']:.1f}° against {pl['beamwidth_deg']:.1f}°, so it also takes in more reverberation.\n"
             f"- **The short row costs {snr_l - snr_s:.1f} dB and {ps['beamwidth_deg'] / pl['beamwidth_deg']:.1f} times the beam width.** At 12 km on the ship-sized target it has {margin(ps, 'ship'):+.1f} dB of margin against {margin(pl, 'ship'):+.1f} dB for the long row"
             + (f"; where the margin is negative the table says what source level or pulse would restore it" if margin(ps, "ship") < 0.0 or margin(pl, "ship") < 0.0 else "") + ".\n"
             "- **Static and face builds share everything in the module**: expected beam, gain and reach per row, the four-board harness, the calibration procedure. They differ in the platform: motion, the\n"
             "  attitude source, the projector's place, cabling and where the compute sits.\n"
             "- On the test AUV itself the prototype also uses a 0.1 s pulse (10 dB less processing gain) for short-range trials; its own reach is in the plan's table above.\n")
    if S:
        ts = S["trade_space"]["fixed_channels"]
        L.append("Kept as trade-space rows only, not as builds (the owner: \"Keep at 32\"): " + "; ".join(
            f"{k}: beam {v['beamwidth_deg']:.1f}°, row gain {v['gain_isotropic_noise_db']:.1f} dB" + (f" and +{v['rows_detection_gain_db']:.1f} dB for the rows at the detector" if v["rows"] > 1 else "") + f", reach {_km(v['reach_ship_m'])} / {_km(v['reach_small_m'])} km"
            for k, v in ts.items() if v["hydrophones_per_row"] != 32) + " (`trade_space.fixed_channels` of the study).\n")
    return L


# The 3 x 40 face (3.6 m rows) as a NAMED ALTERNATE array beside the default 3 x 32 (the owner, 2026-12-03: "leave both options
# documented and tested so we dont have to run again"; sonar-qr88). The default stays flank_face_3x32 (REQUIREMENT_BUILD).
ARRAY_ALTERNATES = ("flank_face_3x40", "flank_face_3x40_2ring", "flank_face_3x40_4ring", "flank_face_3x40_8k", "flank_face_3x40_ss5")


def array_alternates() -> list:
    """Both array options side by side: the default 3 x 32 and the 3 x 40 family with its source options (tools/face3x40_study.py:
    the row's numbers and the planner's free-field 12 km margin; the measured deep-site acceptance from
    docs/tasks/face3x40_deep12_eval.json when it exists). The full account: docs/tasks/FACE_3X40_STUDY.md."""
    import face3x40_study as F
    M = _json_tasks("face3x40_deep12_eval.json")
    L = ["### Array alternate: the 3 x 40 face (3.6 m rows)\n",
         f"The default stays `{REQUIREMENT_BUILD}` (3 x 32 at 0.15 m, 4.8 m rows). The 3 x 40 family (40 at 0.09 m, 3.6 m rows; the owner: \"i think we can only do 3.6 "
         "basically\") is a named alternate with its source options, documented and tested beside it (`docs/tasks/FACE_3X40_STUDY.md`). "
         "Free field: one row's SNR at 12 km on the +25 dB target less what the build's detector needs (`buildspec.performance`; ours).\n",
         "| Build | Rows x hydrophones, pitch | Band, pulse, rms level | Beam at band centre (unshaded) | Row gain vs sea noise (10 log N) | Free-field margin at 12 km | Measured at the deep site, sea state 3 |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for name in (REQUIREMENT_BUILD,) + ARRAY_ALTERNATES:
        b = F.build_numbers(name, sites=False)
        c = b["band"]["centre"]
        meas = "—"
        if M:
            got = [(k, v) for k, v in M["variants"].items() if v["build"] == name]
            meas = "; ".join((f"`{k}`: not run" if v["status"] != "run" else
                              f"`{k}` ({len(v['seeds'])} seeds): " + ", ".join(f"{t} {x['detected']}/{x['pings']}" for t, x in v["targets"].items()) + f", {v['false_detections']} false")
                             for k, v in got) or "not run"
        L.append(f"| `{name}`{' (default)' if name == REQUIREMENT_BUILD else ''} | {b['rows']} x {b['per_row']}, {b['pitch_m'] * 100:g} cm | {b['band_hz'][0] / 1e3:g}-{b['band_hz'][1] / 1e3:g} kHz, "
                 f"{b['pulse_s']:g} s, {b['source_level_db_rms']:g} dB | {c['beamwidth_unshaded_deg']:.2f}° | {c['directivity_isotropic_db']:.1f} ({c['gain_independent_noise_db']:.1f}) dB | "
                 f"{b['planner_free_field']['margin_ship_12km_db']:+.1f} dB | {meas} |")
    L.append("")
    return L


def _json_tasks(name):
    p = ROOT / "docs" / "tasks" / name
    return json.loads(p.read_text()) if p.exists() else None


def projector_options() -> list:
    from gpusonar import live
    B = _json("flank_elevation_bench.json")
    L = ["### The projector's direct sound: \"Just blank?\"\n"]
    L.append("The owner: \"What can we do about the projector? Just blank?\" Blanking, meaning the chain ignores samples taken during the transmit, is necessary and is not enough. Numbers first, all from the\n"
             "build files (`gpusonar.buildspec.describe`: source level − 20 log₁₀(distance to the nearest hydrophone), through the files' sensitivity and gain):\n")
    L.append("| Build | Projector to nearest hydrophone | Direct level there | At the ADC | Over full scale | Direct sound ends | First sync burst after that | Distance for full scale | Source level for full scale |\n"
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    ds = {}
    for name in ("flank_testauv_1x32", "flank_static_2x32", "flank_static_3x32", "flank_face_1x32", "flank_face_2x32", "flank_face_3x32"):
        _, d, _ = build(name)
        ds[name] = d
        dr = d["direct"]
        gap = (d["reference_times_s"][0] - dr["ends_s"]) * 1e3 if d.get("reference_times_s") else None
        L.append(f"| `{name}` | {dr['nearest_m']:.2f} m | {dr['level_db']:.0f} dB re 1 µPa | {dr['volts']:.0f} V | **{dr['over_full_scale_db']:+.0f} dB** | {dr['ends_s']:.3f} s | "
                 + (f"{gap:.1f} ms" if gap is not None else "—") + f" | {dr['distance_for_full_scale_m']:.0f} m | {dr['source_level_for_full_scale_db']:.0f} dB |")
    d = ds["flank_face_3x32"]
    dr = d["direct"]
    L.append(f"\nThe files' gain and full scale ARE the plan's figures for the capture board (\"43 dB preamp, 37 mVpp full scale\": {d['gain_db']:g} dB and 18.5 mV peak at the input, {d['adc_full_scale_v']:.2f} V after the gain), so the computation with the plan's\n"
             f"figures is the same computation: full scale is {d['input_full_scale_pressure_db']:.0f} dB re 1 µPa at the hydrophone. What is NOT the plan's is the hydrophone sensitivity ({d['sensitivity_db']:g} dB re 1 V/µPa, a placeholder): a hydrophone\n"
             "10 dB less sensitive would overload 10 dB less and need 10 dB more signal everywhere else. The face builds' projector sits at the bottom centre of the face (the owner, 2026-12-03; exact offset unconfirmed); the static and test-AUV positions are placeholders. These figures take a point source equal in every direction: a free-flooded ring with a vertical axis radiates least along its axis, where the rows sit, so they overstate what the rows will see by an amount not on record.\n")
    L.append(f"**What blanking does and does not do.** With a {d['pulse_s']:g} s pulse nothing inside {d['blind_range_m']:g} m is usable whatever the inputs do, because echoes from there arrive during the transmit. So the samples lost to\n"
             "blanking cost nothing by themselves. What matters is (a) that the inputs are not damaged; (b) how long after the pulse ends they take to recover, because that time adds to the blind range\n"
             f"({0.5 * d['sound_speed'] * 0.01:g} m per 10 ms); (c) that the synchronisation bursts and any calibration signal do not fall inside the transmit or the recovery. On (c) the shipped timing is a finding: the first burst is\n"
             f"{(d['reference_times_s'][0] - dr['ends_s']) * 1e3:.1f} ms after the direct sound ends at the farthest hydrophone on the face. The build validator now warns of it.\n")
    blank_key = next((k for k in live.DEFAULTS if "blank" in k), None)
    from gpusonar.sim import receiver
    overload_model = hasattr(receiver, "overload_config")
    L.append(f"**Every hydrophone is overloaded, not only the nearest.** On the face (three rows) {dr['hydrophones_overloaded']} of {d['channels']} are, from {dr['over_full_scale_farthest_db']:+.1f} dB at the farthest ({dr['farthest_m']:.2f} m) to "
             f"{dr['over_full_scale_db']:+.1f} dB at the nearest; the direct sound falls to full scale only {dr['distance_for_full_scale_m']:.1f} m from the projector, so **no position on a {d['platform']['span_m']:g} m face avoids it**: at least\n"
             f"{dr['gain_reduction_needed_db']:.1f} dB of gain reduction during the transmit is needed, or inputs that are built to be overloaded. The first usable range is {dr['min_range_memoryless_m']:.0f} m with an input that has no memory "
             f"({ds['flank_testauv_1x32']['direct']['min_range_memoryless_m']:.0f} m with the 0.1 s pulse), plus {dr['range_per_ms_of_recovery_m']:.2f} m per millisecond of recovery. These are peak levels (add 3 dB if a source level is an rms figure) and the water path only: "
             "hull-borne and electrical coupling from the amplifier are not modelled and could exceed it.\n")
    DS = _json("direct_sound_study.json")
    if DS and "flank_long_range_3row" in DS:
        sm = DS["flank_long_range_3row"]["summary"]
        L.append(f"The simulator now models this (`transmit.direct_path`, `receive.overload`; `tools/direct_sound_study.py`): its per-hydrophone figures for the face are {sm['overload_db_farthest']:+.1f} to {sm['overload_db_nearest']:+.1f} dB over full scale, "
                 f"{sm['hydrophones_overloaded']} of {sm['hydrophones']} overloaded, full scale at {sm['distance_for_no_overload_m']:.1f} m (`design/direct_sound_study.json`; the same closed form as here, checked against the simulated samples). "
                 "Its recovery parameter sets are illustrative: no board has been measured. Blanking alone suffices only if the front end has no memory; a gain switch of more than the overload removes the problem at its source.\n")
    L.append("| Option | What it buys | What it costs or needs | Known? |\n| --- | --- | --- | --- |")
    step = [(k, 20.0 * np.log10(k)) for k in (2.0, 4.0, 8.0)]
    L.append("| Ignore window in the chain (blanking) | discards the samples of the transmit and of the recovery; " + (f"`chain.{blank_key}`" if blank_key else "the chain today starts at the receive window "
             f"(`receive.window`, from the blind range); a configurable blanking window is being added to the chain separately") + " | nothing; it protects nothing | yes |")
    L.append(f"| Input clamp or limiter (protection) | survival at {dr['over_full_scale_db']:+.0f} dB over full scale ({dr['volts']:.0f} V equivalent at the ADC, {dr['volts'] / 10 ** (d['gain_db'] / 20):.2f} V at the input) | a recovery time after the clamp releases: **unknown** | "
             "the plan says of its own integrated design \"preamp inputs are clamped\"; for the PMM6081 it gives no damage threshold and no clamp: unknown |")
    L.append(f"| Switchable or time-varying input gain | {dr['over_full_scale_db']:.0f} dB less gain during the transmit removes the overload; a ramp afterwards is a TVG (the record format carries one) | the board must offer it | "
             "unknown: the plan lists \"other gain options\" among its questions for Flank |")
    L.append("| Move the projector | 6 dB per doubling of distance: " + ", ".join(f"×{k:g} ({dr['nearest_m'] * k:.1f} m): {dr['over_full_scale_db'] - g:+.0f} dB" for k, g in step)
             + f"; full scale at {dr['distance_for_full_scale_m']:.0f} m | room on the platform; beyond the face it means a pole, or below or behind the hull; the direct sound then ends later "
             f"({1e3 / d['sound_speed']:.2f} ms per metre) | geometry: yes |")
    L.append(f"| A projector with a null towards the array, or a baffle | must deliver {dr['over_full_scale_db']:.0f} dB towards the nearest hydrophone to reach full scale, more for margin | a directional source or a structure at 4–6 kHz "
             f"(a wavelength is {d['wavelength_m'] * 100:.0f} cm); no product is assumed | unknown |")
    L.append("| Lower source level, longer pulse, same energy | each 3 dB less level is twice the pulse: " + ", ".join(
        f"−{x:g} dB: {d['pulse_s'] * 10 ** (x / 10):.0f} s, blind inside {0.5 * d['sound_speed'] * d['pulse_s'] * 10 ** (x / 10) / 1e3:.1f} km" for x in (3.0, 6.0, 10.0))
             + f". The 12 km budget is unchanged (it depends on energy); full scale would need −{dr['over_full_scale_db']:.0f} dB, a {d['pulse_s'] * 10 ** (dr['over_full_scale_db'] / 10):.0f} s pulse: not a way out by itself | blind range and ping interval grow with the pulse | yes |")
    L.append("| Schedule the sync bursts clear of the transmit | the bursts survive | `sync.reference.lead_s` in the spec (after the recovery time), or open the window later | yes, once the recovery time is |")
    f2 = (B or {}).get("scenarios", {}).get("face_2row")
    L.append("\n**Position and the multipath depth bias.** The projector's place also moves the bias a shallow channel puts on depth: with the projector beside the rows in the end margin the two-row check at 3 km reads "
             + (f"{min(f2['depth_m']):.0f}–{max(f2['depth_m']):.0f} m for a target at {f2['true_depth_m']:.0f} m" if f2 else "low")
             + " (`flank_elevation_bench.json`); an earlier run with it 1.5 m below the array's centre read closer to the truth. Below the array was better on that count; it is one geometry, not a rule.\n")
    L.append("**Recommended combination.** (1) Protection first: a clamp or limiter at every input, or confirmation from the board's documentation that the inputs survive the level in the table. (2) The projector as far\n"
             "from the nearest hydrophone as the platform allows; every doubling is 6 dB less to recover from. (3) An ignore window in the chain from the trigger to the end of the direct sound plus the measured\n"
             "recovery. (4) The first sync burst after that window. (5) Lower gain during the transmit if the board offers it. Not recommended as the fix: a longer, weaker pulse.\n")
    L.append("**To measure on the bench before hardware is frozen.** Recovery time of an input against overload level (0, +10, +20, +30 dB over full scale, a burst as long as the pulse); the damage threshold from the\n"
             "board's documentation or its maker; whether the reference burst summed into an input survives next to an overloaded hydrophone signal. The spec carries the results: `projector.blanking_after_s`,\n"
             "`boards.overload_damage_vpp`, `boards.gain_switchable` (all unknown today). "
             + ("Also on the bench: coupling from the amplifier into the inputs through the hull and the wiring, with the projector out of the water. "
                "The simulator's receiver has an overload and recovery model (`receive.overload`, with `transmit.direct_path`): a measured recovery time can be tried on the short-range scenarios "
                "(`flank_testauv_direct_overload*`) before hardware is frozen.\n" if overload_model else
                "An input-overload and recovery model for the simulator's receiver (`receive.overload` in a sonar file) is being added separately; it is the way to try a recovery time against the short-range scenarios. "
                "It is not in this tree, so nothing here simulates the direct sound.\n"))
    return L


def _cylinder(C: dict) -> str:
    """What the class cases say of the rigid cylinder, from the file."""
    by = next((v for k, v in C["cases"].items() if "cylinder" in k), None)
    v = by and next((x for x in by.values() if not x.get("error")), None)
    if not v:
        return "The cylinder case was not run."
    if v["pings_detected"] < v["pings"]:
        return f"The cylinder is seen on {v['pings_detected']} of {v['pings']} pings, those where it is abeam: aspect, not range, decides it."
    return (f"The cylinder is detected on all {v['pings']} pings (median {v['median_snr_db']:.1f} dB) as it crosses broadside; off that aspect its echo falls by tens of decibels "
            "(the cylinder table above), and aspect, not range, decides it.")


def _held(by: dict, lead: str) -> str:
    """'<lead> on 6 / 6 / 6 of 6 pings with 1 / 2 / 3 rows (median SNR 17.8 / 14.9 / 14.2 dB)' from one case of flank_12km.json."""
    rows = [r for r in sorted(by) if not by[r].get("error")]
    if not rows:
        return f"{lead}: not run"
    return (f"{lead} on " + " / ".join(str(by[r]["pings_detected"]) for r in rows) + f" of {by[rows[0]]['pings']} pings with " + " / ".join(rows) + " row" + ("s" if rows != ["1"] else "")
            + " (median SNR " + " / ".join("—" if by[r]["median_snr_db"] is None else f"{by[r]['median_snr_db']:.1f}" for r in rows) + " dB over the local background)")


# Whom the 12 km requirement (DESIGN.md FLK-3) is for: the owner, 2026-11-26 (D-235). Primary class first.
REQUIREMENT_CLASSES = ("large_submerged", "ship")
REQUIREMENT_OWNER = ("2026-11-26", "Large submerged mostly but also Large Ship is what we care about")
# Owner approvals Q51, Q52, Q55, Q62, Q67, Q68 (sonar-bh5c): single-ping Pd >= 0.5 at false_alarms_per_ping <= 1e-3 (the deployed
# `cfar.false_alarms_per_ping`; an earlier comment here said 2.5, which is D-288's test budget, not the deployed one) in
# non-shadow waters up to sea state 3 (6.9 m/s wind) on baseline flank_face_3x32 (2 s, 197 dB HFM + cfar.hull_span_m: 100.0)
# and up to sea state 5 (12.6 m/s wind) on alternate flank_face_3x32_ss5 (4 s, 203 dB HFM); downward-refracting thermocline
# shadow zones (`summer_60m_mud_profile` near-surface ship) are outside no-dive surface-layer reach.
# The requirement's false-alarm rate (Q51 to Q68): 1e-3 a ping. Not the deployed budget: since D-360 (`cal_s350e7` +
# `tail_span_m: 60.0`, `buildspec.LONG_RANGE_CFAR`; 2e-4 under D-349) the long-range builds plan their detector at 3.5e-5
# sample, 5.0e-6 cell and 2.0e-6 hull (4.2e-5 nominal a ping) to hold this requirement at 95 % across 20 000 pings.
REQUIREMENT_FALSE_ALARMS_PER_PING = 1e-3
SHADOW_SITES = ("summer_60m_mud_profile",)
REQUIREMENT_OPEN = ("the specific operating area's measured profile, noise and bottom backscatter (illustrative sites are "
                    "tabulated below; `summer_60m_mud_profile`'s thermocline shadow on a near-surface ship is outside no-dive "
                    "surface-layer reach, Q55)")
REQUIREMENT_BUILD = "flank_face_3x32"
# The sea state of the requirement: the owner, 2026-11-27 (D-255). The baseline is the shipped face up to sea state 3; the alternate,
# its own build, at sea state 5. The margins are computed from each build's own plan and compared against the trade study's transmit grid.
REQUIREMENT_SEA_STATE_OWNER = ("2026-11-27", "Make it sea state 5 but have that as an alternate and the baseline is sea state 3 (i.e. for testing and "
                               "prototyping, so the first design end to end can be ss3)")
# Baseline: 2 s at 197 dB HFM (D-256) + cfar.hull_span_m: 100.0 (the detector D-288; the default since D-293, owner approval Q67).
# Alternate: upgraded from the former 4 s at 200 dB LFM placeholder to the measured working 4 s at 203 dB HFM (Q68, D-260
# `candidate_ss5_hfm4p203`); its source a vertical stack of two Neptune T170 rings (the owner, 2026-12-03; it replaced an unconfirmed
# `2 x Massa TR-1075D` side-by-side pair). The baseline's projector: one Neptune T170 ring.
REQUIREMENT_DESIGNS = {"baseline": {"build": "flank_face_3x32", "option": "2 s 197 dB", "sea_state": 3},
                       "alternate": {"build": "flank_face_3x32_ss5", "option": "4 s 203 dB", "sea_state": 5}}
SEA_STATE_SITE = "deep_no_bottom_return_sea_state_5"        # the illustrative site the alternate is for


def requirement_classes_text() -> str:
    """'`large_submerged` first and `ship` second (the owner, 2026-11-26: "...")'."""
    return (f"`{REQUIREMENT_CLASSES[0]}` first and `{REQUIREMENT_CLASSES[1]}` second (the owner, {REQUIREMENT_OWNER[0]}: "
            f"\"{REQUIREMENT_OWNER[1]}\")")


def requirement_scope_text() -> str:
    """Accepted FLK-3 specification (Q51, Q52, Q55, Q62, Q67, Q68; wind speeds from acoustics.sea_state_wind_speed)."""
    from gpusonar import acoustics as ac
    det = bs.detection(bs.derive(bs.load(REQUIREMENT_BUILD)))
    w3 = ac.sea_state_wind_speed(REQUIREMENT_DESIGNS["baseline"]["sea_state"])
    w5 = ac.sea_state_wind_speed(REQUIREMENT_DESIGNS["alternate"]["sea_state"])
    nom = det.get("nominal_false_alarms_per_ping")
    plan_fa = (f"{det['false_alarms_per_ping']:g} sample, {nom:g} nominal a ping"
               if nom and nom != det["false_alarms_per_ping"] else f"{det['false_alarms_per_ping']:g} a ping")
    return (f"**Accepted requirement scope (Q51, Q52, Q55, Q62, Q67, Q68)**: single-ping `P_d >= {det['probability']:g}` at "
            f"`false_alarms_per_ping <= {REQUIREMENT_FALSE_ALARMS_PER_PING:g}` (the deployed detector planned at {plan_fa} "
            f"with `cfar.noise_model: map` and `tail_span_m: 60.0` since D-360; 2e-4 under D-349) for `{REQUIREMENT_CLASSES[0]}` and `{REQUIREMENT_CLASSES[1]}` "
            f"(+25 dB reference classes) at 12 km in **non-shadow waters up to sea state 3 ({w3:g} m/s wind)** on the baseline "
            f"`flank_face_3x32` (2 s, 197 dB HFM + `cfar.hull_span_m: 100.0`) and **up to sea state 5 ({w5:g} m/s wind)** on the "
            f"alternate `flank_face_3x32_ss5` (4 s, 203 dB HFM, its source a vertical stack of two Neptune T170 rings in phase (`2 x Neptune T170 (vertical stack)`, the owner, 2026-12-03; 203 dB at its 19.1 % duty `unconfirmed`)); "
            "downward-refracting thermocline shadow zones (`summer_60m_mud_profile` near-surface ship) are outside no-dive "
            "surface-layer reach and remain printed below.")


_TWELVE_KM_CACHE: dict = {}


def twelve_km_by_site():
    """The 12 km requirement's classes at the free-field design point and at each illustrative site, from the code's own figures:
    the free-field budget of the shipped face (`buildspec.performance`, its +25 dB "ship" entry moved by each class's low target
    strength against the ship class's) and the depth plan of that face (docs/design/flank_depth_planner.json, recommended own
    depth) for the sites of the trade study (docs/design/flank_trade_study.json). None when either file is missing.
    The 12 km figures are at the own depth of the best 12 km margin (depthplan.at_range_of_interest: the planner's
    `margin_planned`); where no own depth holds a class at 12 km the planner recommends the reach-planned depth instead
    (sonar-9c0x), carried as `criterion`, `recommended_own_depth_m`, `recommended_reach_m` and `recommended_margin_db`.

    Per (site, class): margin at 12 km (one row's SNR over what the detector needs, worst over the class's depths, low target
    strength), whether it is held, the planner's `limited_by` at 12 km and `reach_limited_by` at the reported reach, its
    decomposition (free field at the site's noise + propagation against spherical spreading - reverberation = margin), reach and
    recommended own depth. Sites are ordered worst first by the primary class, then the second."""
    from gpusonar import depthplan
    from gpusonar import target_classes as tc
    cache_key = (id(_json), id(_deep12), REQUIREMENT_BUILD, json.dumps(REQUIREMENT_DESIGNS, sort_keys=True), SHADOW_SITES)
    if cache_key in _TWELVE_KM_CACHE:
        return copy.deepcopy(_TWELVE_KM_CACHE[cache_key])
    P, T = _json("flank_depth_planner.json"), _json("flank_trade_study.json")
    if not P or not T:
        return None
    plans = P["builds"][REQUIREMENT_BUILD]["plans"]
    sites = [s["name"] for s in T["sites"] if s["name"] in plans]
    ts_low = {c["name"]: float(np.min(np.atleast_1d(c["target_strength_db"]))) for c in tc.load("reference_classes")}
    perf = bs.performance(bs.derive(bs.load(REQUIREMENT_BUILD)))
    free = {}
    for c in REQUIREMENT_CLASSES + ("xl_auv",):
        off = ts_low[c] - ts_low["ship"]
        free[c] = {"ts_low_db": ts_low[c], "margin_db": margin(perf, "ship") + off, "pd": pd_of(perf, "ship") if off == 0.0 else None}
    rows = {}
    for s in sites:
        p = plans[s]
        for c in REQUIREMENT_CLASSES + ("xl_auv",):
            k = p["classes"][c]
            rec, plan_rec = depthplan.at_range_of_interest(k), k["recommended"]       # the 12 km figures: the best 12 km margin's own depth
            rows[(s, c)] = {"site": s, "title": p["environment"]["title"], "class": c, "margin_db": rec["margin_db"], "held": rec["margin_db"] >= 0.0,
                            "limited_by": rec["limited_by"], "reach_limited_by": rec["reach_limited_by"],
                            "free_field_db": k["free_field_margin_db"], "propagation_db": rec["factor_db"],
                            "reverberation_db": rec["margin_noise_only_db"] - rec["margin_db"], "reach_m": rec["reach_m"],
                            "farthest_range_held_m": rec.get("farthest_range_held_m", rec["reach_m"]),
                            "window_end": rec["reach_m"] >= max(p["ranges_m"]), "own_depth_m": rec["own_depth_m"], "pd": rec["detection_probability"],
                            "criterion": plan_rec.get("criterion", depthplan.CRITERION_MARGIN), "recommended_own_depth_m": plan_rec["own_depth_m"],
                            "recommended_reach_m": plan_rec["reach_m"], "recommended_margin_db": plan_rec["margin_db"],
                            "recommended_farthest_range_held_m": plan_rec.get("farthest_range_held_m", plan_rec["reach_m"])}
    sites.sort(key=lambda s: tuple(rows[(s, c)]["margin_db"] for c in REQUIREMENT_CLASSES))
    failing = {c: [s for s in sites if not rows[(s, c)]["held"]] for c in REQUIREMENT_CLASSES + ("xl_auv",)}
    designs, alternate_rows = requirement_designs(T)
    # A site the baseline does not hold is "covered" when the alternate holds both classes there (its own plan).
    covered = [s for s in sites if all((alternate_rows.get((s, c)) or {}).get("held") for c in REQUIREMENT_CLASSES)]
    shadow_sites = [s for s in sites if s in SHADOW_SITES]
    res = {"build": REQUIREMENT_BUILD, "rows_on_face": perf["detection"]["rows"], "sites": sites, "rows": rows, "failing": failing, "free": free,
           "probability": perf["detection"]["probability"], "false_alarms_per_ping": perf["detection"]["false_alarms_per_ping"],
           "grid_tree": T.get("git_head_when_run"), "designs": designs,
           "alternate_rows": alternate_rows, "covered_by_alternate": covered, "shadow_sites": shadow_sites}
    _TWELVE_KM_CACHE[cache_key] = res
    return copy.deepcopy(res)


def requirement_designs(T: dict) -> tuple:
    """(designs, alternate_rows): per design (REQUIREMENT_DESIGNS) its build, sea state and transmit option, and both classes'
    margins at 12 km at the deep site at that sea state with the bubble law the sea-state-5 site states (computed from each
    build's own plan via `depthplan.plan` with its deployed `cfar.hull_span_m: 100.0` threshold, and paired with the trade
    study's pre-Q67 `hull_span_m: 0` grid in `grid_margins_db`), with the baseline's at the next sea state; and the alternate's
    plan at SEA_STATE_SITE as stated, per class (margin, held, own depth). Ours; sites illustrative, target strengths assumed."""
    from gpusonar import depthplan, environment
    grid = ((T.get("transmit") or {}).get("grid") or {}).get("results") or {}
    envs = environment.load_list("illustrative")
    law = next((e.get("bubble_model") for e in envs if e["name"] == SEA_STATE_SITE), None)
    deep_base = next(e for e in envs if e["name"] == "deep_no_bottom_return")
    designs = {}
    alt_plan = None
    (site,) = [e for e in envs if e["name"] == SEA_STATE_SITE]
    site_phys = {k: v for k, v in site.items() if k not in ("name", "title")}
    for name, dsg in REQUIREMENT_DESIGNS.items():
        n = dsg["sea_state"]
        spec_d = bs.load(dsg["build"])
        d_d = bs.derive(spec_d)
        cls_d = bs.target_classes_of(spec_d, range_m=12000.0)
        env_n = {**{k: v for k, v in copy.deepcopy(deep_base).items() if k not in ("wind_speed_m_s", "sea_state", "bubble_model")},
                 "name": f"deep_no_bottom_return__ss{n}__{law}", "sea_state": int(n), "bubble_model": law}
        pl_n = depthplan.plan(d_d, env_n, cls_d)
        if name == "alternate" and {k: v for k, v in env_n.items() if k not in ("name", "title")} == site_phys:
            alt_plan = pl_n
        cell = (grid.get(f"deep_no_bottom_return__ss{n}__{law}") or {}).get(dsg["option"]) or {}
        nxt_margins = {}
        nxt_cell = (grid.get(f"deep_no_bottom_return__ss{n + 1}__{law}") or {}).get(dsg["option"]) or {}
        if nxt_cell:
            env_nxt = {**env_n, "name": f"deep_no_bottom_return__ss{n + 1}__{law}", "sea_state": int(n + 1)}
            pl_nxt = depthplan.plan(d_d, env_nxt, cls_d)
            nxt_margins = {c: depthplan.at_range_of_interest(pl_nxt["classes"][c])["margin_db"] for c in REQUIREMENT_CLASSES}
        designs[name] = {
            **dsg,
            "bubble_law": law,
            "threshold_db": pl_n["threshold_db"],
            "margins_db": {c: depthplan.at_range_of_interest(pl_n["classes"][c])["margin_db"] for c in REQUIREMENT_CLASSES},
            "next_sea_state_margins_db": nxt_margins,
            "grid_margins_db": {c: (cell.get(c) or {}).get("margin_db") for c in REQUIREMENT_CLASSES},
        }
    if alt_plan is not None:
        plan = alt_plan
    else:
        spec = bs.load(REQUIREMENT_DESIGNS["alternate"]["build"])
        plan = depthplan.plan(bs.derive(spec), site, bs.target_classes_of(spec, range_m=12000.0))
    alternate_rows = {}
    for c in REQUIREMENT_CLASSES:
        rec = depthplan.at_range_of_interest(plan["classes"][c])                   # the best 12 km margin (sonar-9c0x)
        alternate_rows[(SEA_STATE_SITE, c)] = {"margin_db": rec["margin_db"], "held": rec["margin_db"] >= 0.0, "own_depth_m": rec["own_depth_m"]}
    designs["alternate"]["margins_db"] = {c: alternate_rows[(SEA_STATE_SITE, c)]["margin_db"] for c in REQUIREMENT_CLASSES}
    M = _deep12()
    if M:
        designs["baseline"]["measured"] = M["acceptance"].get("baseline")
        # Q68, D-260: flank_face_3x32_ss5 now transmits the working 4 s HFM at 203 dB (`candidate_ss5_hfm4p203`, the same transmission);
        # the former 4 s 200 dB LFM placeholder (`alternate` in doppler_deep12_eval.json) is retained as `former_measured`.
        if M["acceptance"].get("candidate_ss5_hfm4p203"):
            designs["alternate"]["measured"] = dict(M["acceptance"]["candidate_ss5_hfm4p203"], measured_as=True)
            designs["alternate"]["former_measured"] = M["acceptance"].get("alternate")
        else:
            designs["alternate"]["measured"] = M["acceptance"].get("alternate")
        designs["alternate"]["measured_other_filters"] = {k: M["acceptance"].get(k) for k in ("alternate_bank", "alternate_hfm") if M["acceptance"].get(k)}
        designs["candidates"] = {k: v for k, v in M["acceptance"].items() if k.startswith("candidate_")}
    return designs, alternate_rows


def _deep12():
    """docs/tasks/doppler_deep12_eval.json (tools/deep12_eval.py: the deep site through the simulator and both chain engines), or None."""
    path = ROOT / "docs" / "tasks" / "doppler_deep12_eval.json"
    return json.loads(path.read_text()) if path.exists() else None


# The evidence under FLK-3's status (audit 2026-12-03). "met" was the owner's (D-293); since D-329 (the owner, 2026-12-04) the
# status is "partly met" while the measured false-alarm rate is over the requirement (false_alarm_builds_over). These say what
# it rests on and what was not measured. Facts: D-260 (one seed; 6 pings and 4 target-free pings a case), the scene files
# (the measured own depth), the depth plan (own depth per class per site) and the scope (Q55: the excluded site).
DEEP12_SEEDS = 1                                         # D-260: "one seed, 6 pings and 4 target-free pings a case"
DEEP12_SCENES = {"baseline": "flank_12km_deep", "alternate": "flank_12km_deep_sea_state_5"}
EXCLUDED_SITES = {"summer_60m_mud_profile": "the summer thermocline bends rays down onto lossy mud, so a near-surface `ship` "
                                            "lies in a shadow zone; outside no-dive surface-layer reach by the owner's scope (Q55)"}


def flk3_evidence(X: dict) -> dict:
    """What FLK-3's "met" rests on, as data: seeds, pings, hits out of pings per measured case, target-free pings and false
    detections, the measured own depth, the sites left out of scope and why, and the planner's own depth per class per site
    (with whether one depth for both classes was run). From doppler_deep12_eval.json, the two deep scenes and `X`."""
    M = _deep12() or {}
    acc, bg = M.get("acceptance") or {}, M.get("background_default_budget") or {}
    D = X.get("designs") or {}
    measured = {}
    for name in ("baseline", "alternate"):
        a = (D.get(name) or {}).get("measured")
        if not a:
            measured[name] = None
            continue
        sc = bs.load_yaml(bs.config_dir() / "scenarios" / f"{DEEP12_SCENES[name]}.yaml")
        free = bg.get(a["case"]) or {}
        measured[name] = {"case": a["case"], "scene": DEEP12_SCENES[name], "seeds": DEEP12_SEEDS,
                          "hits": {lb: (v["detected"], v["pings"]) for lb, v in a["targets"].items()},
                          "target_free_pings": free.get("pings"), "false_detections": free.get("false_detections"),
                          "own_depth_m": float(sc["platform"]["position"][2])}
    sites = {}
    alt = X.get("alternate_rows") or {}
    for s in X["sites"]:
        depths = {c: X["rows"][(s, c)]["own_depth_m"] for c in REQUIREMENT_CLASSES}
        sites[s] = {"baseline_own_depth_m": depths, "one_depth_for_both": "the same depth" if len(set(depths.values())) == 1 else "not run",
                    "alternate_own_depth_m": {c: alt[(s, c)]["own_depth_m"] for c in REQUIREMENT_CLASSES if (s, c) in alt} or None}
    return {"measured": measured, "excluded": {s: EXCLUDED_SITES.get(s, "not stated") for s in X.get("shadow_sites") or []},
            "sites": sites, "measured_sites_only": sorted({SEA_STATE_SITE, "deep_no_bottom_return"})}


def flk3_evidence_text(X: dict) -> str:
    """The evidence of `flk3_evidence` in one plain paragraph, printed beside each "met"."""
    E = flk3_evidence(X)
    parts = []
    for name, m in E["measured"].items():
        if m is None:
            parts.append(f"{name}: not measured through the chain")
            continue
        parts.append(f"{name} case `{m['case']}` (scene `{m['scene']}`): {m['seeds']} seed, " + ", ".join(f"`{lb}` {d} of {n} pings" for lb, (d, n) in m["hits"].items())
                     + f"; {m['false_detections']} false detections in {m['target_free_pings']} target-free pings; own depth {m['own_depth_m']:.0f} m for every target (one depth for both classes: run)")
    per_site = "; ".join(f"`{s}`: " + ", ".join(f"`{c}` at {v:.0f} m" for c, v in e["baseline_own_depth_m"].items()) + f" (one depth for both classes: {e['one_depth_for_both']})"
                         + ("; alternate " + ", ".join(f"`{c}` at {v:.0f} m" for c, v in e["alternate_own_depth_m"].items()) + " (one depth for both classes: not run)"
                            if e["alternate_own_depth_m"] and len(set(e["alternate_own_depth_m"].values())) > 1 else "")
                         for s, e in E["sites"].items())
    excl = "; ".join(f"`{s}` ({why})" for s, why in E["excluded"].items()) or "none"
    return ("**Evidence behind \"met\", and what was not measured**: measured through the simulator and both chain engines "
            "(`docs/tasks/doppler_deep12_eval.json`, D-260; ours) at the two deep sites only, " + "; ".join(parts) + ". "
            f"Excluded from scope: {excl}. The per-site table is the planner's (`docs/design/flank_depth_planner.json`; the four "
            f"shallower sites are not measured through the chain), and it holds each class at the own depth of that class's best 12 km margin "
            f"(baseline, then alternate where planned): {per_site}. "
            + false_alarm_text() + alternate_five_seeds_text() + audit_measurements_text())


AUDIT_JSON = ROOT / "docs" / "tasks" / "audit_measurements.json"
AUDIT_BUILDS = {"baseline": "flank_face_3x32", "alternate": "flank_face_3x32_ss5"}


def _audit() -> dict:
    """docs/tasks/audit_measurements.json (sonar-esy9), or {} when absent."""
    return json.loads(AUDIT_JSON.read_text()) if AUDIT_JSON.exists() else {}


def false_alarm_builds_over() -> list:
    """The deployed builds whose measured false-alarm rate fails to hold `false_alarms_per_ping <= 1e-3` at 95 %:
    evaluated on the deployed D-360 (`cal_s350e7`) 20 000-ping proof (`docs/tasks/falsealarm_5scv/pooled_{base,alt}.json`,
    where `tail_span_m: 60.0` has 0.0000 dB threshold shift and only merges weaker trailing components < 60 m behind an
    existing detection on the same ping and beam, so it cannot add isolated detections on target-free pings); [] when held.
    Falls back to D-349 (`falsealarm_d349`) or pre-D-349 (`audit_measurements.json`) if absent."""
    P360 = d360_proof()
    if len(P360) == len(PROOF_FILES):
        return [r["build"] for r in P360.values() if not r["proof"]["shows_requirement_95"] or r["proof"]["rate_95"][0] > 1e-3]
    fa = _audit().get("false_alarm") or {}
    if not all(b in fa for b in AUDIT_BUILDS.values()):
        return []
    return [b for b in AUDIT_BUILDS.values() if fa[b]["rate_95"][0] > 1e-3]


def false_alarm_text() -> str:
    """What the false-alarm requirement rests on: the pre-D-349 (`audit_measurements.json`), D-349 (`falsealarm_d349`) and
    deployed D-360 (`falsealarm_5scv`) measurements, else the statement that 4 target-free pings cannot show it."""
    A = _audit()
    fa = A.get("false_alarm") or {}
    if not all(b in fa for b in AUDIT_BUILDS.values()):
        return ("A false-alarm rate of 1e-3 a ping cannot be shown by 4 target-free pings: with none seen, the 95 % upper bound on the rate "
                "is about 3 / N a ping, so about 3000 pings are needed; one seed gives no spread.")
    parts = []
    for name, b in AUDIT_BUILDS.items():
        r = fa[b]
        parts.append(f"{name} `{b}` at sea state {SEA_STATE_OF.get(b, '?')}: {r['found']} false detections in {r['pings']} target-free pings "
                     f"({r['per_ping']:.1e} a ping; 95 % upper bound {r['rate_upper_95_one_sided']:.1e} a ping"
                     + (f", exact interval {r['rate_95'][0]:.1e} to {r['rate_95'][1]:.1e}" if r["found"] else "") + ")")
    held = all(fa[b]["rate_upper_95_one_sided"] <= 1e-3 for b in AUDIT_BUILDS.values())
    above = [b for b in AUDIT_BUILDS.values() if fa[b]["rate_95"][0] > 1e-3]
    if held:
        verdict = "both upper bounds are at or under 1e-3 a ping"
    elif above:
        verdict = ("**the measured rate before D-349 was over the requirement's 1e-3 a ping, its exact 95 % interval wholly above it, for "
                   + ", ".join(f"`{b}`" for b in above) + "**: that measurement contradicts `false_alarms_per_ping <= 0.001` at this site "
                   "(the owner, 2026-12-04: FLK-3 was partly met before D-360, not met for false alarms at the deep 12 km site; D-329)")
    else:
        verdict = "the upper bounds are not under 1e-3 a ping: the count does not show the rate, nor contradict it"
    attr = []
    for r in A.get("false_alarm_runs") or []:
        if r.get("no_hull") and r["reverberation_kept"]:
            attr.append(f"`{r['build']}` {r['found']} with the hull scale, {r['no_hull']['found']} without, on the same {r['pings']} pings")
        elif not r["reverberation_kept"]:
            attr.append(f"`{r['build']}` with no boundary reverberation {r['found']} in {r['pings']} pings"
                        + (f" ({r['no_hull']['found']} without the hull scale)" if r.get("no_hull") else ""))
    if attr:
        verdict += "; where they come from: " + "; ".join(attr)
    w = fa[AUDIT_BUILDS["baseline"]]["window_m"]
    return ("**False alarms at the default budget, measured** (`docs/tasks/audit_measurements.json`, sonar-esy9; ours; history on the deployed chain "
            f"before D-349 (`noise_model: replica`, 1e-3 a ping) with its hull scale on the deep scene's target-free pings, the scene's "
            f"{w[0] / 1e3:.1f} to {w[1] / 1e3:.1f} km window): " + "; ".join(parts) + f"; {verdict}." + d349_false_alarm_text() + d360_false_alarm_text())


D349_SETS = ["cfar.noise_model=map", "cfar.false_alarms_per_ping=2.0e-4"]     # the long-range default under D-349


def d349_false_alarm_text() -> str:
    """The long-range default under D-349 (`noise_model: map` at 2e-4 a ping, the owner 2026-12-04), as D-339 measured it on the
    same pings as the chain before (docs/tasks/audit_measurements.json `noise_model`); empty when the file holds none."""
    runs = (_audit().get("noise_model") or {}).get("runs") or []
    parts = []
    for name, b in AUDIT_BUILDS.items():
        found = pings = 0
        for r in runs:
            c = next((c for c in (r.get("chains") or {}).values() if c.get("sets") == D349_SETS), None)
            if r["build"] == b and r["background"] == "as the scene has it" and c is not None:
                found += int(c["at_floor"]["found"])
                pings += int(c["at_floor"]["pings"])
        if pings:
            parts.append(f"{name} `{b}` {found} in {pings} ({found / pings:.1e} a ping)")
    if not parts:
        return ""
    text = (" **History: the long-range default under D-349** (`cfar.noise_model: map`, `false_alarms_per_ping: 2.0e-4`; D-339's counts on the "
            "same pings, `docs/tasks/AUDIT_MEASUREMENTS.md`): " + "; ".join(parts) + ".")
    proof = d349_proof_text()
    return text + (" " + proof if proof else " The 10 000-ping proof (`GPUSONAR_JOB=falsealarm`) has not run, so the status above stands.")


PROOF_DIR = ROOT / "docs" / "tasks" / "falsealarm_d349"     # D-349's proof: four parts on disjoint seeds, pooled (detector_search_factor.py --pool)
PROOF_5SCV_DIR = ROOT / "docs" / "tasks" / "falsealarm_5scv"   # D-360's proof (`cal_s350e7`): 10 000 pings per build + 5-seed deep12 acceptance
DEEP12_5SCV_JSON = PROOF_5SCV_DIR / "deep12_5seed.json"
PROOF_FILES = {"baseline": "pooled_base.json", "alternate": "pooled_alt.json"}
D360_VARIANT = "cal_s350e7"


def d349_proof() -> dict:
    """The pooled proof of D-349 by role ({} when the files are absent): docs/tasks/falsealarm_d349/pooled_{base,alt}.json."""
    out = {}
    for role, f in PROOF_FILES.items():
        path = PROOF_DIR / f
        if path.exists():
            out[role] = json.loads(path.read_text())[AUDIT_BUILDS[role]]
    return out


def d349_proof_text() -> str:
    """D-349's 10 000-ping proof as the pooled JSONs give it, worst first: FLK-3 shown or not, the rate against the detector's own
    budget, then the detector before D-349 on the same pings. Every number read from the files; empty when they are absent."""
    P = d349_proof()
    if len(P) != len(PROOF_FILES):
        return ""
    parts, ratios, folds, shown, above = [], [], [], [], []
    for role, r in P.items():
        q, b = r["proof"], r["variants"]["before"]
        sea = (r.get("set") or [""])[0].split("=")[-1]
        parts.append(f"{role} `{r['build']}` at sea state {sea}: {q['found']} in {q['pings']} ({q['rate']:.1e} a ping; 95 %: "
                     f"{q['rate_95'][0]:.1e} to {q['rate_95'][1]:.1e}; one-sided 95 % upper bound {q['rate_upper_95_one_sided']:.1e})")
        ratios.append(q["rate"] / q["budget"])
        folds.append(b["found"] / q["found"] if q["found"] else float("inf"))
        shown.append(bool(q["shows_requirement_95"]))
        above.append(bool(q["contradicts_budget_95"]))
    before = " and ".join(f"{r['variants']['before']['found']} in {r['variants']['before']['pings']}" for r in P.values())
    if all(shown):
        verdict = "FLK-3's 1e-3 a ping is shown at 95 % for both builds"
    elif any(shown):
        verdict = ("**FLK-3 is not shown for both builds** under D-349: only the " + " and ".join(k for k, v in zip(P, shown) if v) +
                   "'s one-sided 95 % upper bound was at or under 1e-3, so FLK-3 stayed partly met under D-349")
    else:
        verdict = "**FLK-3 is not shown** under D-349: neither one-sided 95 % upper bound was at or under 1e-3, so FLK-3 stayed partly met under D-349"
    where = ("both 95 % intervals lie wholly above it" if all(above) else
             "the 95 % intervals lie wholly above it for " + (" and ".join(k for k, v in zip(P, above) if v) or "neither build"))
    return (f"**The D-349 10 000-ping proof** (`docs/tasks/falsealarm_d349/pooled_base.json`, `pooled_alt.json`; four L4 jobs on "
            f"disjoint seeds, pooled; ours): " + "; ".join(parts) + f". {verdict}. The measured rate is {min(ratios):.1f} to "
            f"{max(ratios):.1f} times the detector's own budget of 2e-4 a ping, and {where}: the budget is a setting, "
            f"not the rate achieved. The detector before D-349 on the same pings: {before} "
            f"({min(folds):.1f} to {max(folds):.1f} times as many).")


def d360_proof() -> dict:
    """The pooled 20 000-ping proof of the deployed D-360 default (`cal_s350e7`) by role ({} when absent):
    docs/tasks/falsealarm_5scv/pooled_{base,alt}.json `variants['cal_s350e7']`."""
    out = {}
    for role, f in PROOF_FILES.items():
        path = PROOF_5SCV_DIR / f
        if path.exists():
            r = json.loads(path.read_text())[AUDIT_BUILDS[role]]
            v = (r.get("variants") or {}).get(D360_VARIANT)
            if v is not None:
                out[role] = {"build": r["build"], "set": r.get("set"), **v}
    return out


def d360_false_alarm_text() -> str:
    """The deployed long-range default since D-360 (`cal_s350e7` + `tail_span_m: 60.0`): 20 000-ping deep-site proof
    (`docs/tasks/falsealarm_5scv/pooled_{base,alt}.json`) and 5-seed 12 km target acceptance (`deep12_5seed.json`)."""
    P = d360_proof()
    if len(P) != len(PROOF_FILES):
        return ""
    parts, shown = [], []
    total_pings = 0
    for role, r in P.items():
        q = r["proof"]
        sea = (r.get("set") or [""])[0].split("=")[-1]
        parts.append(f"{role} `{r['build']}` at sea state {sea}: {q['found']} in {q['pings']} ({q['rate']:.1e} a ping; 95 %: "
                     f"{q['rate_95'][0]:.1e} to {q['rate_95'][1]:.1e}; one-sided 95 % upper bound {q['rate_upper_95_one_sided']:.2e})")
        shown.append(bool(q["shows_requirement_95"]))
        total_pings += int(q["pings"])
    verdict = ("**FLK-3's `false_alarms_per_ping <= 1e-3` is shown at 95 % for both builds** across "
               f"{total_pings} target-free pings (`tail_span_m: 60.0` has 0.0000 dB threshold shift and only merges weaker trailing "
               "components < 60 m behind an existing detection on the same ping and beam, so it cannot add isolated detections on "
               "target-free pings)" if all(shown) else "**FLK-3 is not shown for both builds**")
    d12_txt = ""
    if DEEP12_5SCV_JSON.exists():
        d12 = json.loads(DEEP12_5SCV_JSON.read_text())
        d12_parts = []
        for role, b in AUDIT_BUILDS.items():
            arm = (d12.get(b) or {}).get(D360_VARIANT)
            if not arm:
                continue
            tg = arm["targets"]
            hits = ", ".join(f"`{lb}` {tg[lb]['hits']} of {tg[lb]['pings']}" for lb in ("closing", "oblique", "crossing", "ship", "point"))
            fails = f"fails at seed {arm['failed_seeds']}" if arm["failed_seeds"] else "holds all 5 seeds"
            d12_parts.append(f"{role} `{b}` (sea state {SEA_STATE_OF[b]}): {hits} pings, {fails}, "
                             f"{arm['false_detections_bg']} false detections in {arm['background_pings']} background pings")
        if d12_parts:
            d12_txt = (" Five-seed 12 km acceptance on the same `cal_s350e7` budgets (`docs/tasks/falsealarm_5scv/deep12_5seed.json`, "
                       "seeds 61..65; ours): " + "; ".join(d12_parts) + ".")
    return (" **The deployed long-range default since D-360** (`cal_s350e7` + `tail_span_m: 60.0`: `cfar.noise_model: map`, "
            "`false_alarms_per_ping: 3.5e-5`, `cell_false_alarms_per_ping: 5.0e-6`, `hull_false_alarms_per_ping: 2.0e-6`, "
            "`tail_span_m: 60.0`; nominal budget 4.2e-5 a ping; `docs/tasks/falsealarm_5scv/pooled_base.json`, `pooled_alt.json`, "
            "four L4 runs on D-349's exact disjoint seeds, pooled; ours): " + "; ".join(parts) + f"; {verdict}." + d12_txt)


SEA_STATE_OF = {"flank_face_3x32": 3, "flank_face_3x32_ss5": 5}


def audit_measurements_text() -> str:
    """The five-seed acceptance on the deployed chain (hull scale on and off) and at one own depth for both classes, from
    docs/tasks/audit_measurements.json (sonar-esy9); empty when the file holds none."""
    A = _audit()
    runs, plan = (A.get("deep12") or {}).get("runs") or {}, A.get("planner") or {}
    if not runs:
        return ""

    def hits(a, labels=("closing", "oblique", "crossing", "ship", "point")):
        return ", ".join(f"`{lb}` {a['targets'][lb]['detected']} of {a['targets'][lb]['pings']}" for lb in labels)

    def fails(a):
        bad = [s for s, ok in a["accepted_by_seed"].items() if not ok]
        return f"the acceptance fails at seed {', '.join(bad)}" if bad else "the acceptance holds at every seed"
    out = []
    for name, b in AUDIT_BUILDS.items():
        arms = runs.get(b) or {}
        on, off = arms.get("hull"), arms.get("nohull")
        if not on:
            continue
        s = (f"{name} `{b}` at sea state {SEA_STATE_OF[b]}, own depth {on['own_depth_m']:.0f} m, {len(on['seeds'])} seeds: {hits(on)} pings; {fails(on)}; "
             f"{on['false_detections']} false detections in {on['target_free_pings']} target-free pings")
        if off:
            s += f"; without the hull scale (the same records): {hits(off, ('closing', 'oblique'))} pings, {fails(off)}"
        out.append(s)
    text = (" **Five seeds on the deployed chain** (`docs/tasks/audit_measurements.json`, sonar-esy9; ours; the builds as shipped: the projector "
            "at the bottom centre, `cfar.hull_span_m: 100.0`, bearings -60 to 60 degrees, the climatology profile): " + "; ".join(out) + ".")
    depth = []
    for name, b in AUDIT_BUILDS.items():
        pl, arms = plan.get(b), runs.get(b) or {}
        if not pl:
            continue
        own = pl["own_depth_m"]
        measured = []
        for arm, a in sorted(arms.items(), key=lambda kv: kv[1]["own_depth_m"]):
            if arm == "nohull":
                continue
            measured.append(f"at {a['own_depth_m']:.0f} m {fails(a)} (`ship` {a['targets']['ship']['detected']} of {a['targets']['ship']['pings']}, "
                            f"`oblique` {a['targets']['oblique']['detected']} of {a['targets']['oblique']['pings']})")
        depth.append(f"{name} at sea state {pl['sea_state']}: the planner gives `large_submerged` {own['large_submerged']:.0f} m, `ship` {own['ship']:.0f} m, "
                     f"both together best at {pl['together_own_depth_m']:.0f} m (the weaker {pl['together_weaker_margin_db']:+.1f} dB); measured "
                     + "; ".join(measured))
    if depth:
        text += (" **One own depth for both classes at the deep site** (the same file; five seeds; the depth for both is the planner's "
                 "`together` best, the largest margin of the weaker class): " + "; ".join(depth) + ".")
    return text


def alternate_five_seeds_text() -> str:
    """The sea-state-5 alternate over five seeds (docs/tasks/face3x40_deep12_eval.json, variant 3x32_ss5_4s_203; D-322), said
    beside FLK-3's "met" since D-325 (the owner, 2026-12-03): the "met" for sea state 5 rests on D-260's one seed."""
    path = ROOT / "docs" / "tasks" / "face3x40_deep12_eval.json"
    v = (json.loads(path.read_text()).get("variants") or {}).get("3x32_ss5_4s_203") if path.exists() else None
    if not v:
        return ""
    hits = ", ".join(f"`{lb}` {t['detected']} of {t['pings']} pings" for lb, t in v["targets"].items() if lb in ("closing", "oblique"))
    failed = [str(k) for k, ok in v["accepted_by_seed"].items() if not ok]
    return (f" **Sea state 5 on the alternate, over {len(v['seeds'])} seeds** (`docs/tasks/face3x40_deep12_eval.json`, D-322; ours): {hits}; "
            + (f"the acceptance (every target on half its pings) fails at seed {', '.join(failed)}" if failed else "the acceptance holds at every seed")
            + ". The \"met\" for sea state 5 rests on D-260's one seed (D-325).")


def sweep_word(d: dict) -> str:
    """'hyperbolic' or 'linear': the sweep of a derived build (its sonar's `transmit.waveform`)."""
    w = d["sonar_config"]["transmit"]["waveform"]
    return "hyperbolic" if (w.get("type") == "hfm" or (w.get("type") == "sampled" and w.get("source") == "hfm")) else "linear"


def measured_words(a: dict) -> str:
    """'**fails** for `closing` 0 of 6, ...; passes `crossing` 6 of 6, ...' of one design's measured acceptance."""
    bad = [f"`{lb}` {v['detected']} of {v['pings']}" for lb, v in a["targets"].items() if v["verdict"] == "FAIL"]
    good = [f"`{lb}` {v['detected']} of {v['pings']}" for lb, v in a["targets"].items() if v["verdict"] == "PASS"]
    if not bad and all(lb in a["targets"] for lb in ("closing", "oblique")):
        hulls = " / ".join(f"{a['targets'][lb]['margin_db']:+.2f}" for lb in ("closing", "oblique"))
        return (f"holds every target ({', '.join(good)}), the two resolved hulls by {hulls} dB (closing / oblique; one seed: **thin**)"
                + (f" [measured as `{a['case']}`, the same transmission, before the default moved]" if a.get("measured_as") else ""))
    return ("**fails** for " + ", ".join(bad) + "; " if bad else "") + "passes " + (", ".join(good) or "nothing")


def designs_text(X: dict) -> str:
    """The requirement by sea state, one sentence per design, the figures computed (`requirement_designs`)."""
    from gpusonar import acoustics as ac
    D = X["designs"]
    b, a = D["baseline"], D["alternate"]
    c1, c2 = REQUIREMENT_CLASSES
    wb = ac.sea_state_wind_speed(b["sea_state"])
    wb_nxt = ac.sea_state_wind_speed(b["sea_state"] + 1)
    wa = ac.sea_state_wind_speed(a["sea_state"])

    def m(d, k="margins_db"):
        return f"`{c1}` {d[k][c1]:+.1f} dB, `{c2}` {d[k][c2]:+.1f} dB"
    return (f"**By sea state (the owner, {REQUIREMENT_SEA_STATE_OWNER[0]}: \"{REQUIREMENT_SEA_STATE_OWNER[1]}\"; D-255)**: the **baseline** "
            f"(`{b['build']}`, the shipped transmitter, {b['option']}, a hyperbolic sweep with the plain filter since D-256 and `cfar.hull_span_m: 100.0` since Q67) "
            f"holds both classes at 12 km at the deep site with the {b['bubble_law']} bubble law up to sea state {b['sea_state']} ({wb:g} m/s wind: "
            f"{m(b)}; at sea state {b['sea_state'] + 1}, {wb_nxt:g} m/s wind: {m(b, 'next_sea_state_margins_db')}); the **alternate** for sea state {a['sea_state']} ({wa:g} m/s wind, "
            f"`{a['build']}`, the same face with {a['option']} hyperbolic sweep, Q68 / D-260, its source a vertical stack of two Neptune T170 rings in phase (`2 x Neptune T170 (vertical stack)`, the owner, 2026-12-03; 203 dB at its 19.1 % duty `unconfirmed`)) "
            f"holds both at sea state {a['sea_state']} ({m(a)}, its own plan at `{SEA_STATE_SITE}`), "
            "each for an echo with no radial speed (`docs/design/flank_trade_study.md` sections 0 and 0a; ours, illustrative sites, assumed target strengths)."
            + (" **Measured** through the simulator and both chain engines at that site (`docs/tasks/doppler_deep12_eval.json`, `docs/tasks/DOPPLER.md` \"Deep site at 12 km\"; "
               "ours, one seed, 6 pings; held: detected on half the pings or more): the planner's margins hold for an unresolved, non-moving target (the +25 dB point), not for the "
               f"class's hull whose five highlights resolve in range; the baseline at sea state {b['sea_state']} ({wb:g} m/s wind) {measured_words(b['measured'])}; "
               f"the alternate ({a['option']} hyperbolic, plain filter) at sea state {a['sea_state']} ({wa:g} m/s wind) {measured_words(a['measured'])} "
               "(D-293 reports +2.1 to +3.4 dB on resolved 100 m hulls with `cfar.hull_span_m: 100.0`, detector D-288; "
               "`doppler_deep12_eval.json` holds no sea-state-5 case run with it)"
               + (f"; the former 4 s at 200 dB linear placeholder {measured_words(a['former_measured'])}" if a.get("former_measured") else "")
               + "; sea state 4 (9.8 m/s wind) is not held by the baseline (covered by the sea-state-5 alternate)."
               if b.get("measured") and a.get("measured") else "")
            + (" **Candidates measured** (opt-in cases, `docs/tasks/DOPPLER.md` DM.5 and DM.6; D-256 baseline `ss3_hfm2`, Q68 / D-260 alternate `ss5_hfm4_203`): "
               + "; ".join(f"{v['what']}: " + (("every target held, the resolved hulls by " + " / ".join(f"{v['targets'][lb]['margin_db']:+.1f}" for lb in ("closing", "oblique")) + " dB (closing / oblique; one seed)")
                          if v["accepted"] else measured_words(v)) for v in X["designs"]["candidates"].values()) + "."
               if X["designs"].get("candidates") else ""))


def _db(v: float) -> str:
    """+1.2 / -3.4 / 0.0 (no signed zero)."""
    return "0.0" if abs(v) < 0.05 else f"{v:+.1f}"


def _what_costs(r: dict) -> str:
    """The term that costs most where 12 km is not held, in words."""
    terms = {"the site's noise (free field already short)": r["free_field_db"], "propagation (below spherical spreading)": r["propagation_db"],
             "reverberation": -r["reverberation_db"]}
    word, v = min(terms.items(), key=lambda kv: kv[1])
    return word if v < 0.0 else "—"


def _lobe(reach_m: float, farthest_m) -> str:
    """'' when the farthest range held is the (continuous) reach; else the farthest lobe beside it, labelled (sonar-9c0x)."""
    if farthest_m is None or farthest_m <= reach_m:
        return ""
    return f" (farthest lobe {farthest_m / 1e3:.1f} km: a single lobe, grid-dependent)"


def _recommended_txt(r: dict) -> str:
    """The planner's recommended own depth for a row of `twelve_km_by_site`: the same depth (criterion margin at 12 km), or,
    where no own depth holds the class at 12 km, the reach-planned depth with its reach and margin (sonar-9c0x)."""
    if r.get("criterion", "margin_at_range_of_interest") == "margin_at_range_of_interest":
        return f"{r['recommended_own_depth_m']:.0f} m (`margin_at_range_of_interest`)"
    return (f"{r['recommended_own_depth_m']:.0f} m (`reach`: reach {r['recommended_reach_m'] / 1e3:.1f} km{_lobe(r['recommended_reach_m'], r.get('recommended_farthest_range_held_m'))}, "
            f"{r['recommended_margin_db']:+.1f} dB at 12 km)")


def twelve_km_sites_table(X: dict) -> list:
    """The per-site table of the 12 km requirement's two classes, worst first, and xl_auv as information."""
    L = [f"**At the illustrative sites** (`{X['build']}`, {X['rows_on_face']} rows; the depth plan, `docs/design/flank_depth_planner.json` by `tools/flank_depth_planner.py --shipped`, "
         f"the same model as `docs/design/flank_trade_study.json` bound A with `cfar.hull_span_m: 100.0`; margin at 12 km of one row's SNR over what the build's detector needs for a detection probability of {X['probability']:g} "
         "on one ping, at the low end of the class's assumed target strength, worst over its depths, at the own depth with the best margin at 12 km; free field at the site's noise + propagation against "
         "spherical spreading − reverberation = margin; reach is continuous coverage at that depth: the farthest range up to which every range from the nearest evaluated is held "
         "(the farthest range held at all, gaps allowed, is printed beside it as a single-lobe figure where it differs); where no own depth holds a class at 12 km the planner recommends the own depth of the "
         "largest reach instead, in the last column (`criterion` `reach`, sonar-9c0x; the rule: `gpusonar.depthplan.OWN_DEPTH_RULE`, worked through in `docs/handoff/EXAMPLES.md`); "
         "status **ours**, every site **illustrative**, every target strength **assumed**). "
         f"Worst first, by `{REQUIREMENT_CLASSES[0]}`:\n",
         f"| Site | Class | Margin at 12 km | Held at 12 km | Alternate (`{REQUIREMENT_DESIGNS['alternate']['build']}`, {REQUIREMENT_DESIGNS['alternate']['option'].replace(' s ', ' s, ')}): margin at 12 km, own depth | Noise or reverberation at 12 km (the planner's `limited_by`) | Noise or reverberation at reach (the planner's `reach_limited_by`) | Free field at the site's noise / propagation / reverberation | Where not held, the largest cost | Reach | Own depth of the best 12 km margin | The planner's recommended own depth (`criterion`) |\n"
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    alt = X.get("alternate_rows") or {}
    for s in X["sites"]:
        for c in REQUIREMENT_CLASSES:
            r = X["rows"][(s, c)]
            a = alt.get((s, c))
            a_txt = "not planned" if a is None else f"{a['margin_db']:+.1f} dB, {'held' if a['held'] else 'not held'}, at {a['own_depth_m']:.0f} m"
            L.append(f"| `{s}`: {r['title']} | `{c}` | {r['margin_db']:+.1f} dB | {'yes' if r['held'] else 'no'} | {a_txt} | {r['limited_by']} | {r['reach_limited_by']} | "
                     f"{_db(r['free_field_db'])} / {_db(r['propagation_db'])} / {_db(-r['reverberation_db'])} dB | {'—' if r['held'] else _what_costs(r)} | "
                     f"{r['reach_m'] / 1e3:.1f} km{' (the window' + chr(39) + 's end)' if r['window_end'] else ''}{_lobe(r['reach_m'], r['farthest_range_held_m'])} | {r['own_depth_m']:.0f} m | {_recommended_txt(r)} |")
    n = len(X["sites"])
    lines = []
    for c in REQUIREMENT_CLASSES:
        bad = X["failing"][c]
        lines.append(f"`{c}` is held at {n - len(bad)} of {n} sites" + (": not at " + ", ".join(f"`{s}` ({X['rows'][(s, c)]['margin_db']:+.1f} dB, reach {X['rows'][(s, c)]['reach_m'] / 1e3:.1f} km{_lobe(X['rows'][(s, c)]['reach_m'], X['rows'][(s, c)]['farthest_range_held_m'])})" for s in bad) if bad else ""))
    L.append("\n" + "; ".join(lines)
             + (f". The alternate (`{REQUIREMENT_DESIGNS['alternate']['build']}`, planned at `{SEA_STATE_SITE}` only) holds both classes at " + ", ".join(f"`{s}`" for s in X["covered_by_alternate"]) + "."
                if X.get("covered_by_alternate") else ".")
             + " At `summer_60m_mud_profile`, the summer thermocline bends rays downward onto lossy mud so a near-surface `ship` lies in a shadow zone "
               f"({X['rows'][('summer_60m_mud_profile', 'ship')]['margin_db']:+.1f} dB): explicitly outside no-dive surface-layer reach under the accepted FLK-3 scope (Q55).\n")
    xl = X["failing"]["xl_auv"]
    L.append(f"For information, not the requirement: `xl_auv` (+{X['free']['xl_auv']['ts_low_db']:g} dB at its low end, the small target of the tables below) at 12 km is held at {n - len(xl)} of {n} sites ("
             + "; ".join(f"`{s}` {X['rows'][(s, 'xl_auv')]['margin_db']:+.1f} dB, reach {X['rows'][(s, 'xl_auv')]['reach_m'] / 1e3:.1f} km{_lobe(X['rows'][(s, 'xl_auv')]['reach_m'], X['rows'][(s, 'xl_auv')]['farthest_range_held_m'])} (`reach_limited_by` {X['rows'][(s, 'xl_auv')]['reach_limited_by']})"
                         + (f"; recommended by reach: {X['rows'][(s, 'xl_auv')]['recommended_own_depth_m']:.0f} m, reach {X['rows'][(s, 'xl_auv')]['recommended_reach_m'] / 1e3:.1f} km{_lobe(X['rows'][(s, 'xl_auv')]['recommended_reach_m'], X['rows'][(s, 'xl_auv')]['recommended_farthest_range_held_m'])}"
                            if X['rows'][(s, 'xl_auv')]['criterion'] == "reach" else "") for s in X["sites"]) + ").\n")
    return L


def twelve_km() -> list:
    S, B, R, K =(_json(n) for n in ("flank_elevation_study.json", "flank_elevation_bench.json", "flank_range_study.json", "flank_12km.json"))
    T = bs.measured_timings()
    from gpusonar.sim.noise import wenz_spectrum_db
    r = 12000.0
    options = [("1 × 32 long", build("flank_face_1x32")), ("2 × 32 long", build("flank_face_2x32")), ("3 × 32 long", build("flank_face_3x32")),
               ("1 × 32 short (the test AUV's row, for comparison)", build("flank_face_1x32", pitch_m=0.09)),
               ("1 × 46 (fills 7 m)", build("flank_face_2x32", rows=1, heights_m=None, count=46, module=None)), ("1 × 64 in 7 m", build("flank_face_2x32", rows=1, heights_m=None, count=64, pitch_m=0.109, module=None)),
               ("2 × 48 in 7 m", build("flank_face_2x32", count=48, pitch_m=0.146, module=None))]
    main = {k: v for k, v in options[:3]}
    _, d3, p3 = main["3 × 32 long"]
    _, d2, p2 = main["2 × 32 long"]
    _, d1, p1 = main["1 × 32 long"]
    f_lo, f_hi = d3["band_hz"]
    c = d3["sound_speed"]
    dep = d3["deploy"]["chain"]
    roll = dep["elevation"]["roll_sigma_deg"]
    grad = dep["elevation"]["gradient_sigma_per_s"]
    sync_us = B["scenarios"]["rehearsal"]["worst_residual_us"] if B else None
    X = twelve_km_by_site()
    L = ["### The 12 km design point\n"]
    if X:
        fr = X["free"]
        c1, c2 = REQUIREMENT_CLASSES
        failing = [s for s in X["sites"] if s in set(X["failing"][c1]) | set(X["failing"][c2])]
        whom = (f"**Whom 12 km is for: {requirement_classes_text()}** (requirement FLK-3; classes in `configs/builds/targets/reference_classes.yaml`, every target strength **assumed**). "
                + requirement_scope_text() + " "
                f"At the low end of their assumed strengths `{c1}` is {fr[c1]['ts_low_db']:+g} dB and `{c2}` {fr[c2]['ts_low_db']:+g} dB, so the free-field tables below, "
                f"which use a **ship-sized target of {fr['ship']['ts_low_db']:+g} dB**, "
                + ("give the figures of both" if fr[c1]["ts_low_db"] == fr[c2]["ts_low_db"] else f"give `ship`'s; `{c1}` is {fr[c1]['ts_low_db'] - fr['ship']['ts_low_db']:+g} dB on them")
                + f"; their **small target of {fr['xl_auv']['ts_low_db']:+g} dB** is the low end of `xl_auv`, "
                "kept as **information, not the requirement**. "
                f"In free field both classes are held at 12 km by the {X['rows_on_face']} rows (`{c1}` {fr[c1]['margin_db']:+.1f} dB, `{c2}` {fr[c2]['margin_db']:+.1f} dB); "
                f"at the illustrative sites they are not held by the baseline at " + (", ".join(f"`{s}`" for s in failing) or "none") + " (table below). "
                + designs_text(X) + " " + flk3_evidence_text(X) + f" Site data still open: {REQUIREMENT_OPEN}.")
    else:
        whom = "The per-site figures are pending (`docs/design/flank_depth_planner.json` or `flank_trade_study.json` is missing)."
    L.append("The owner: \"What does it look like for flank at 12km though. Need that design\". This section is self-contained: what the system that detects at 12 km is, and what it can and cannot tell you there.\n"
             + whom + f" Everything is for the full face ({d3['band_hz'][0] / 1e3:g}–{d3['band_hz'][1] / 1e3:g} kHz, a {d3['pulse_s']:g} s {sweep_word(d3)} sweep (D-256), "
             f"{d3['source_level_db']:g} dB re 1 µPa at 1 m, rows of the long module, outer rows {d3['elevation']['baseline_m']:g} m apart).\n")
    if X:
        L.extend(twelve_km_sites_table(X))
    # summary
    L.append("**At 12 km you get** (noise-limited free-field budget; ship-sized target" + (f", the low end of `{REQUIREMENT_CLASSES[0]}` and `{REQUIREMENT_CLASSES[1]}`" if X else "") + "; one sigma; detection: one row's SNR, its margin over what that build's own detector needs for a detection probability of "
             f"{p3['detection']['probability']:g} on one ping, and the probability the detector gives at that SNR):\n\n| Rows | Detection, ship-sized (+25 dB) | Detection, small (+5 dB; `xl_auv`, information) | Bearing | Elevation | Depth with a measured profile | Depth without one |\n| --- | --- | --- | --- | --- | --- | --- |")
    for label, (_, d, perf) in main.items():
        snr_s, snr_m = row_snr(perf, "ship"), row_snr(perf, "small")
        m_s, m_m, pd_s = margin(perf, "ship"), margin(perf, "small"), pd_of(perf, "ship")
        b = bearing_sigma_deg(d, perf, "ship")
        if d["elevation"]:
            e = elevation_sigma_deg(d, perf, "ship")
            clock = d["elevation"]["deg_per_us"] * (sync_us or 0.0)
            known = float(np.sqrt((r * np.radians(e)) ** 2 + (r * np.radians(roll)) ** 2 + (r * np.radians(clock)) ** 2))
            e_txt = f"±{e:.2f}° from noise" + (", as a list of possible angles " + f"{d['elevation']['repeat_spacing_deg']:.1f}° apart unless water depth rules the others out (bearing, range and the track do not depend on it)" if d["rows"] == 2 else ", one answer")
            d_txt, n_txt = f"±{known:.0f} m (noise, roll to {roll:g}°, clocks to {sync_us:.2f} µs)", f"not in metres: ±{r * r * grad / (2 * c):.0f} m from a gradient unknown by {grad:g} /s"
        else:
            e_txt, d_txt, n_txt = "none", "none", "none"
        word = "yes" if pd_s >= 0.9 else ("on most pings" if pd_s >= 0.5 else ("on some pings" if pd_s >= 0.1 else "no"))
        L.append(f"| {label.split(' long')[0]} | {word}: {snr_s:.1f} dB, {m_s:+.1f} dB of margin, Pd {pd_s:.2f} | no: {snr_m:.1f} dB, {-m_m:.0f} dB short | ±{b:.2f}° = ±{r * np.radians(b):.0f} m across "
                 f"(beam {perf['beamwidth_deg']:.1f}°, {r * np.radians(perf['beamwidth_deg']):.0f} m) | {e_txt} | {d_txt} | {n_txt} |")
    L.append("\nFor that to hold: a projector that delivers the source level in this band (none is chosen); hydrophones and inputs whose own noise is below the sea's (parts list); the inputs recovered from the direct sound\n"
             f"well inside the {d3['blind_range_m']:g} m blind range; noise, not reverberation, limiting at 12 km (below); for elevation, boards of different rows synchronised to {d3['elevation']['clock_us_for_error']:.2f} µs and the roll known as stated;\n"
             "for depth in metres, a sound-speed profile along the path. Spreading at least as kind as spherical (in shallow water it is kinder: below).\n")
    # link budget
    noise = p3["noise_spectrum_db"]
    L.append(f"**Link budget at 12 km.** {p3['assumptions']}; noise spectrum level {noise:.1f} dB re 1 µPa²/Hz at {d3['centre_hz'] / 1e3:g} kHz. Blind inside {d3['blind_range_m']:g} m (the pulse); a ping every {d3['ping_interval_s']:.1f} s "
             f"for the {d3['window_m'][0]:g}–{d3['window_m'][1]:g} m window ({60.0 / d3['ping_interval_s']:.1f} a minute). "
             "**This free-field budget is noise-only** (no site: spherical spreading, nothing to scatter). At the build's site, the illustrative 100 m shelf over sand "
             "(`shelf_100m_sand`, its Lambert −27 dB bottom stated and Chapman-Harris at its 5 m/s wind: `gpusonar.environment.boundary_scattering`), the depth plan and the "
             "coverage picture below include the boundaries' reverberation (issue `sonar-w2w3`): it leaves the +25 dB classes noise-limited at 12 km (0.6 dB off their margin) and "
             "limits the +5 dB class to a few kilometres (*Surface interference, own depth, and target classes*). `flank_patrol`'s −3 dB small vehicle at 2.2 km, peak over "
             "background on its beam: 34.3 dB noise-only, 10.3 dB with the term, 6.9 dB in the simulated data (10.2 dB with the vehicle stopped).\n")
    nom3 = p3["detection"].get("nominal_false_alarms_per_ping")
    fa3_txt = (f"{p3['detection']['false_alarms_per_ping']:g} sample, {nom3:g} nominal a ping over this window"
               if nom3 and nom3 != p3["detection"]["false_alarms_per_ping"]
               else f"{p3['detection']['false_alarms_per_ping']:g} a ping over this window")
    L.append(f"SNRs are one row's. *Needed* is what that option's own detector needs of it for a detection probability of {p3['detection']['probability']:g} on one ping, its rows added "
             f"(`buildspec.detection`, from the chain's settings in the build's deployment file; for {p3['detection']['probability_high']:g} add {p3['detection']['threshold_high_db'] - p3['detection']['threshold_db']:.1f} dB). "
             f"It holds the aperture window ({p3['detection']['window_loss_db']:.1f} dB), where the echo falls between the map's samples ({p3['detection']['straddle_loss_db']:.1f} dB), the false-alarm budget "
             f"({fa3_txt}) and the rows; the budget holds the pulse's matched-filter gain and one row's gain against sea noise. Nothing is in both.\n")
    L.append("| Face option | Beam | Row gain (sea noise) | Needed | One row's SNR at 12 km, ship | margin | Pd | at 0.9 | One row's SNR at 12 km, small | short by | Reached at: ship / small (km) | the same at Pd 0.9 |\n"
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for label, (_, d, perf) in options:
        s_, m_ = row_snr(perf, "ship"), row_snr(perf, "small")
        det = perf["detection"]
        L.append(f"| {label} | {perf['beamwidth_deg']:.1f}° | {perf['gain_isotropic_noise_db']:.1f} dB | {det['threshold_db']:.1f} dB | {s_:.1f} dB | {margin(perf, 'ship'):+.1f} dB | {pd_of(perf, 'ship'):.2f} | "
                 f"{s_ - det['threshold_high_db']:+.1f} dB | {m_:.1f} dB | {-margin(perf, 'small'):.1f} dB | {_km(perf['reach_ship_m'])} / {_km(perf['reach_small_m'])} | {_km(perf['reach_ship_high_m'])} / {_km(perf['reach_small_high_m'])} |")
    gap = -margin(p3, "small")
    calm = float(wenz_spectrum_db(np.array([d3["centre_hz"]]), 0.5, 0.5)[0])
    g = {k: bs.detection(d3, rows=k)["rows_gain_db"] for k in (2, 3, 4)}                     # at this detector, this window
    fill = options[4][1][2]["gain_isotropic_noise_db"] - p1["gain_isotropic_noise_db"]
    slope = (p3["row_snr_db"]["ship"]["6000.0"] - p3["row_snr_db"]["ship"]["12000.0"]) / 6.0
    L.append(f"\n**What would close the {gap:.0f} dB for the small target at 12 km** (three rows; each alone):\n\n| Lever | To close it | What one step gives |\n| --- | --- | --- |\n"
             f"| Source level | {d3['source_level_db'] + gap:.0f} dB re 1 µPa at 1 m | dB for dB |\n"
             f"| Pulse length (same level) | {d3['pulse_s'] * 10 ** (gap / 10):.0f} s, blind inside {0.5 * c * d3['pulse_s'] * 10 ** (gap / 10) / 1e3:.0f} km | 3 dB per doubling; the blind range doubles with it |\n"
             f"| Hydrophones in a row | {32 * 10 ** (gap / 10):.0f} at half a wavelength, {32 * 10 ** (gap / 10) * 0.15:.0f} m long | 3 dB per doubling of a filled row; the 7 m zone holds 46: +{fill:.1f} dB (and the owner keeps 32) |\n"
             f"| Rows | not reachable | 2 rows +{g[2]:.1f} dB, 3 rows +{g[3]:.1f} dB, 4 rows +{g[4]:.1f} dB over one |\n"
             f"| Lower noise | {noise - gap:.0f} dB re 1 µPa²/Hz | a calm sea is {calm:.0f} dB: {noise - calm:.0f} dB; the platform's own noise is not in the budget at all |\n"
             f"| Come closer | {_km(p3['reach_small_m'])} km | about {slope:.1f} dB per km between 6 and 12 km |\n")
    L.append(f"The small target at 12 km is not a matter of one lever: it is reached at {_km(p3['reach_small_m'])} km. **These are noise-limited figures with spherical spreading, the cautious case for loss.**")
    if R and R.get("bellhop"):
        b5 = min(R["bellhop"], key=lambda x: abs(x["frequency_hz"] - d3["centre_hz"]))
        L.append(f"In shallow water sound is ducted: Bellhop for 100 m of isovelocity water over sand gives {b5['spherical_one_way_loss_db'] - b5['one_way_loss_db']:.0f} dB less loss each way at {b5['frequency_hz'] / 1e3:g} kHz "
                 f"({b5['one_way_loss_db']:.1f} against {b5['spherical_one_way_loss_db']:.1f} dB; `flank_range_study.json`), which more than covers the small target's shortfall in that water, and at those levels reverberation, not noise, decides.\n")
    # reverberation, through the chain
    if K:
        L.append("**Through the chain, with reverberation** (`tools/flank_12km_study.py`: the ship of `flank_12km`, five points of +18 dB crossing at 6 m/s at 12 km, six pings; C++ chain with each row count's deployment file; SNR is over the local background the detector measures):\n")
        L.append("| Water | Rows | Ship detected on | Median SNR | Track confirmed at ping | Track on the ship | Later arrivals tracked / classed multipath | Other tracks |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
        for label, by in K["cases"].items():
            for rows_, v in by.items():
                if v.get("error"):
                    L.append(f"| {label} | {rows_} | failed: {v['error'][:80]} | | | | | |")
                    continue
                on = ", ".join(f"{t['kind']} at {t['speed_m_s']:.1f} m/s" for t in v["track_on_ship"]) or "none"
                L.append(f"| {label} | {rows_} | {v['pings_detected']} of {v['pings']} pings | " + (f"{v['median_snr_db']:.1f} dB" if v["median_snr_db"] is not None else "—")
                         + f" | {v['track_confirmed_at_ping'] or '—'} | {on} | {v['later_arrivals']['tracks']} / {v['later_arrivals']['classified_multipath']} | " + ", ".join(f"{n} {k}" for k, n in v["track_kinds"].items()) + " |")
        spans = [(v["rows"], p_) for by in K["cases"].values() for v in by.values() if not v.get("error") for p_ in v["per_ping"] if p_.get("extent_m")]
        if spans:
            bh = [p_ for label, by in K["cases"].items() if "Bellhop" in label or "own paths" in label for v in by.values() if not v.get("error") for p_ in v["per_ping"] if p_.get("extent_m")]
            L.append("\nA detection is a group of arrivals, not one arrival (the chain's detector merges what the tracker cannot keep apart): its range is the energy-weighted mean of the group. "
                     + (f"In Bellhop's fields the ship's detection spans {min(p_['extent_m'] for p_ in bh):.0f} to {max(p_['extent_m'] for p_ in bh):.0f} m, its first arrival is within "
                        f"{max(abs(p_['first_range_error_m']) for p_ in bh):.0f} m of the ship and its range reads {np.median([p_['range_error_m'] for p_ in bh]):.0f} m (median) behind it; " if bh else "")
                     + "the study counts a detection as the ship's when the ranges it covers reach the ship, and no later arrival is tracked on its own.\n")
        iso = K["cases"].get("flank_12km: 100 m isovelocity over sand, image-source paths", {})
        quiet = K["cases"].get("the same without reverberation (noise only)", {})
        cmp_ = [(rows_, iso[rows_].get("median_snr_db"), quiet[rows_].get("median_snr_db")) for rows_ in iso if rows_ in quiet and not iso[rows_].get("error") and not quiet[rows_].get("error")]
        if cmp_:
            L.append("\nWhere reverberation rather than noise decides: in the image-source case the ship's SNR with and without the scenario's bottom and surface reverberation is "
                     + "; ".join(f"{rows_} row{'s' if rows_ != '1' else ''}: " + (f"{a:.1f} dB" if a is not None else "not detected") + " against " + (f"{b:.1f} dB" if b is not None else "not detected") for rows_, a, b in cmp_)
                     + ". The image-source paths spread spherically with two bounces and carry far less energy to 12 km than Bellhop's ducted field, so they sit near the noise-limited budget; the Bellhop rows are the shallow-water case."
                     + ("" if K.get("bellhop") else " **Bellhop was not available for this run: the environment rows are missing.**") + "\n")
        sc12 = bs.load_yaml(bs.config_dir() / "scenarios" / "flank_12km.yaml")
        z_a, z_t = float(sc12["platform"]["position"][2]), float(sc12["scene"][0]["positions"][0][2])
        lloyd = 20.0 * np.log10(2.0 * np.sin(2.0 * np.pi * z_a * z_t / (d3["wavelength_m"] * r)))
        L.append(f"**A target near the surface is the hard case for straight rays.** The scenario's ship is at {z_t:g} m and the array at {z_a:g} m: at 12 km the direct path and the surface-reflected one (reflection −1) differ by "
                 f"{2e3 * z_a * z_t / r:.1f} mm, a small fraction of the {d3['wavelength_m'] * 100:.0f} cm wavelength, and nearly cancel: 20 log₁₀(2 sin(2π z₁ z₂ / λR)) = {lloyd:.0f} dB on each leg against the budget's free-field loss, before the bottom's bounces put energy back. "
                 "The noise-limited budget above does not contain this (it is the cautious case for spreading, not for the surface image); the image-source rows of the table do: " + _held(iso, "there the ship is detected")
                 + ". " + _held(K["cases"].get("flank_12km: 100 m isovelocity over sand, Bellhop") or K["cases"].get("flank_12km: 100 m isovelocity over sand, own paths (constant-speed control)", {}), "In Bellhop's field for the same water it is detected") + ". Which is right for a given day is the environment's to say: "
                 "**the 12 km detection of a shallow target rests on the water ducting sound, or on the array's depth, not on the array's size.** The surface term is now in the planner's budget and own depth is planned "
                 "(*Surface interference, own depth, and target classes* above): in non-ducting water the ship is lost with the array at this depth and held with it deep.\n")
        if K.get("not_run"):
            L.append("Not run: " + "; ".join(K["not_run"]) + ".\n")
        L.append("The environments differ by far more than the row count does: the row count buys two to four decibels, the water tens. A downward-refracting profile over a soft bottom can leave nothing at 12 km whatever the array.\n")
    else:
        L.append("\n**Through the chain, with reverberation: pending** (`tools/flank_12km_study.py` writes `docs/design/flank_12km.json`; it has not been run in this tree).\n")
    # bearing
    b3 = bearing_sigma_deg(d3, p3, "ship")
    cone = S["cone_bias_deg"] if S else {}
    L.append(f"**Bearing at 12 km.** The beam is {p3['beamwidth_deg']:.1f}° wide: {r * np.radians(p3['beamwidth_deg']):.0f} m across at 12 km, so two targets closer than that in bearing and in the same range cell are one. A single target's bearing is good to\n"
             f"±{b3:.2f}° (±{r * np.radians(b3):.0f} m across) at the {row_snr(p3, 'ship'):.0f} dB a row has on the ship, the three rows counted as the {p3['rows_detection_gain_db']:.0f} dB they are worth at the detector (the bound for a row of this length, at broadside; steered to 45° it is 1.4 times that). The cone-angle correction is\n"
             f"negligible there: an arrival within {np.degrees(np.arctan2(100.0, r)):.1f}° of level (100 m of water) moves the bearing by less than " + (f"{cone['2.0']['45.0']:.2f}° at 45° off broadside" if cone else "a hundredth of a degree") + ".\n")
    # elevation and depth
    L.append("**Elevation and depth at 12 km** (rows 1.5 m apart; the SNR is the one the budget gives at 12 km, not a nominal 20 dB):\n")
    L.append("| | Ship (+25 dB) | Small (+5 dB) |\n| --- | --- | --- |")
    snr_row = {t: p3["row_snr_db"][t][str(r)] for t in ("ship", "small")}
    L.append(f"| SNR of one row at 12 km | {snr_row['ship']:.1f} dB | {snr_row['small']:.1f} dB: not detected |")
    e2, e3 = elevation_sigma_deg(d2, p2, "ship"), elevation_sigma_deg(d3, p3, "ship")
    L.append(f"| Elevation sigma from noise, 2 rows / 3 rows | {e2:.2f}° / {e3:.2f}° | — |")
    L.append(f"| Depth from noise | {r * np.radians(e2):.0f} m / {r * np.radians(e3):.0f} m | — |")
    if S:
        se = S["sensitivity"]
        L.append("| Depth from roll known to " + " / ".join(f"{k}°" for k in se["roll_depth_error_m"]) + " | " + " / ".join(f"{v[2]:.0f}" for v in se["roll_depth_error_m"].values()) + " m | the same |")
        L.append(f"| Depth from clock error between rows: the budget ({d3['elevation']['clock_us_for_error']:.2f} µs) / reached in simulation ({sync_us:.2f} µs) / the within-row tolerance ({d3['alignment_tolerance_us']:.1f} µs) | "
                 + " / ".join(f"{r * np.radians(d3['elevation']['deg_per_us'] * us):.0f}" for us in (d3["elevation"]["clock_us_for_error"], sync_us, d3["alignment_tolerance_us"])) + " m | the same |")
        for k, v in S["refraction_m"].items():
            L.append(f"| Depth from the profile: mean gradient unknown by {k} /s" + (" (isothermal water against none)" if k == "0.017" else "") + f" | {v['12000.0']:.0f} m | the same |")
    if T.get("stage2"):
        L.append("| Depth from the profile, by rung of the profile ladder | see `docs/design/flank_stage2.json` | |")
    else:
        L.append("| Depth from the profile, by rung of the profile ladder (local sensor; self-built profile; family; measured) | **pending**: `docs/design/flank_stage2.json` does not exist yet; the gradient-prior rows above are what there is | |")
    if S:
        wp3, wp2 = S["three_rows"]["wrong_pick"], S["two_rows"]["wrong_pick"]
        key = max((k for k in next(iter(wp3.values())) if float(k) <= snr_row["ship"]), key=float)
        three = next(v for n, v in wp3.items() if n.startswith("3 rows") and "equal" not in n)[key]
        two = next(v for n, v in wp3.items() if n.startswith("2 rows"))[key] if any(n.startswith("2 rows") for n in wp3) else None
        wide2 = wp2.get("searching -30 to 30 deg", {})
        k2 = max((k for k in wide2 if float(k) <= snr_row["ship"]), key=float) if wide2 else None
        L.append(f"\n**Two rows against three at that SNR.** At {snr_row['ship']:.0f} dB a row (the study's nearest tabulated SNR below it: {float(key):.0f} dB), in clean noise searching ±30°: three rows pick a wrong lobe "
                 f"{100 * three[0]:.1f}% of the time" + (f", two rows {100 * two[0]:.0f}%" if two else "") + (f" (two rows at {float(k2):.0f} dB: {100 * wide2[k2]:.0f}%)" if k2 and not two else "")
                 + f". Two rows' repeats are {d2['elevation']['repeat_spacing_deg']:.1f}° apart and only {S['two_rows']['margin_db']:.1f} dB down, so the chain reports the list of possible angles, not one, unless water depth and range rule the others out: at 12 km in 100 m of water every arrival is within "
                 f"{np.degrees(np.arctan2(2 * 100.0, r)):.1f}° of level (one bounce), well inside the ±{d2['elevation']['unambiguous_half_sector_deg']:.1f}° that leaves one candidate. **So at 12 km in shallow water two rows are not ambiguous; they are in deep water.**\n"
                 "Multipath is the other limit: at 12 km in 100 m of water the direct, surface and bottom echoes are within a fraction of a range cell and of the rows' elevation beam of each other, they merge, and the elevation read is of the\n"
                 "mixture. The shallow-water checks at 1–3 km already show a pull of tenths of a degree that no sigma contains; at 12 km a tenth of a degree is "
                 f"{r * np.radians(0.1):.0f} m.\n")
    L.append(f"**What is knowable at 12 km, honestly.** The angle of arrival at the array to about {e3:.1f}° from noise on the ship-sized target, plus the roll accuracy ({roll:g}° assumed); whether the energy comes from above or below level;\n"
             "which arrival of a group came first; how a track's elevation changes over pings. **Depth in metres only with a sound-speed profile along the path**: without one the gradient prior alone is worth\n"
             + (f"{S['refraction_m']['0.05']['12000.0']:.0f} m at 12 km" if S else "kilometres") + ", more than any water depth, and the report says so in `depth_refraction_sigma_m`.\n")
    L += without_a_profile(d2, d3)
    # tracking
    from gpusonar import live as _live
    confirm = (dep.get("tracker") or {}).get("confirm_hits", _live.DEFAULTS["tracker"]["confirm_hits"])       # the chain's own unless the build says
    L.append(f"**Tracking at 12 km.** {60.0 / d3['ping_interval_s']:.1f} pings a minute on target (one every {d3['ping_interval_s']:.1f} s for the full window). The shipped tracker confirms on {confirm} detections "
             f"(`tracker.confirm_hits`), so a track exists {confirm * d3['ping_interval_s']:.0f} s after the first detection at the earliest, {(confirm - 1) * d3['ping_interval_s']:.0f} s if counted from it; a mover's class needs its speed, "
             f"which at {b3:.2f}° of bearing accuracy ({r * np.radians(b3):.0f} m across) takes several pings more for a crossing target. "
             + ("Measured: the table above gives the ping at which the track on the ship was confirmed in each water and how the later (bounced) arrivals were classed.\n" if K else "Measured figures: pending (`flank_12km.json`).\n"))
    # hardware
    import parts_list
    cpu, gpu = T.get("cpu"), T.get("gpu")
    L.append("**Hardware for the 12 km point** (details and the plan's own words: *Parts list*).\n")
    L.append(f"- **Projector:** {d3['source_level_db']:g} dB re 1 µPa at 1 m over {f_lo / 1e3:g}–{f_hi / 1e3:g} kHz for {d3['pulse_s']:g} s every {d3['ping_interval_s']:.1f} s (duty {100 * d3['pulse_s'] / d3['ping_interval_s']:.1f}%); "
             f"{10 ** ((d3['source_level_db'] - 170.8) / 10):.0f} W acoustic from an omnidirectional source. **None is chosen**; the plan's transducer covers 20–35 kHz.")
    L.append(f"- **Direct sound:** {d3['direct']['level_db']:.0f} dB re 1 µPa at the nearest hydrophone, {d3['direct']['over_full_scale_db']:.0f} dB over the inputs' full scale at the bottom centre of the face (a point source; the ring's vertical pattern would give less, not on record): *The projector's direct sound* above.")
    L.append(f"- **Hydrophones, boards, synchronisation:** {d3['channels']} hydrophones on {d3['n_boards']} boards (three rows), {d2['channels']} on {d2['n_boards']} (two); rows agree to {d3['elevation']['clock_us_for_error']:.2f} µs for {d3['elevation']['clock_error_deg']:g}°.")
    L.append(f"- **Data:** {d3['rate_total_bit_s'] / 1e6:.0f} Mbit/s while receiving (three rows); {d3['samples_per_ping']:,} samples a channel and {d3['record_bytes_per_ping'] / 1e6:.0f} MB a ping for the {d3['window_m'][0]:g}–{d3['window_m'][1]:g} m window, "
             f"{d3['record_bytes_per_hour'] / 1e9:.0f} GB an hour recorded raw (4 bytes a sample), {d3['record_bytes_per_hour_decimated'] / 1e9:.0f} GB an hour decimated by {d3['decimation_factor']}. "
             f"**Recorded {d3['recording_mode']} by default** (the owner's decision; `storage.record`): a decimated recording has lost the synchronisation reference and everything outside the band for good, so raw is the safe default during trials "
             "and `decimated` the documented option for storage-limited runs. For one / two / three rows: "
             + " / ".join(f"{dd['record_bytes_per_hour'] / 1e9:.0f}" for dd in (d1, d2, d3)) + " GB an hour raw, " + " / ".join(f"{dd['record_bytes_per_hour_decimated'] / 1e9:.1f}" for dd in (d1, d2, d3)) + " decimated.")
    cpus = [bs.cpu_seconds_per_ping(build(n)[0]) for n in ("flank_face_1x32", "flank_face_2x32", "flank_face_3x32")]
    if all(cpus):
        L.append("- **Compute: the plan** (the owner's decision on the stage-2 timings). Over the full window the decimate-first stage on a CPU takes " + " / ".join(f"{x['decimate_first']:.1f}" for x in cpus)
                 + f" s a ping for 1 / 2 / 3 rows against {d3['ping_interval_s']:.1f} s between pings: **one row may run on a CPU; two or three rows need a GPU** (`compute.option` defaults to `gpu` for stacked rows and the validator warns of a CPU "
                 "option slower than the ping interval). Over the full window " + parts_list.gpu_full_rate_text(T) + "; the other L4 numbers below are for scenario-size decimated pings.")
    if cpu and gpu:
        L.append(f"- **Compute, both options, measured:** on decimated pings of the `flank_12km` scenario's size the C++ chain takes {cpu['seconds']['1']:.2f} / {cpu['seconds']['2']:.2f} / {cpu['seconds']['3']:.2f} s a ping for 1 / 2 / 3 rows on {cpu['threads']} shared CPU threads, "
                 f"and {gpu['seconds']['1']:.3f} / {gpu['seconds']['2']:.3f} / {gpu['seconds']['3']:.3f} s on an {gpu['header']['gpus'][0]} ({gpu['host_seconds']['1'] / gpu['seconds']['1']:.0f} times its own host's {gpu['header']['host_threads']} threads for one row), with ideal clocks (no board synchronisation stage; D-192 and D-195 give the trials' times with it). "
                 + (f"A full-length raw ping at the boards' rate took {T['cpu_full_rate']['seconds']['1']:.0f} / {T['cpu_full_rate']['seconds']['2']:.0f} / {T['cpu_full_rate']['seconds']['3']:.0f} s on the CPU: not real time against {d3['ping_interval_s']:.1f} s without decimating first. " if T.get("cpu_full_rate") else "")
                 + ("Decimate-first timings: `docs/design/flank_stage2.json`." if T.get("stage2") else "Timings with the decimate-first stage: **pending** (`flank_stage2.json`). Raw full-rate pings have not been run on a GPU."))
    L.append("\n**What the earlier builds reach instead** (noise-limited, ship / small): " + "; ".join(
        f"`{n}`: {_km(build(n)[2]['reach_ship_m'])} / {_km(build(n)[2]['reach_small_m'])} km" for n in ("flank_testauv_1x32", "flank_static_2x32", "flank_static_3x32"))
             + f". They use a {build('flank_testauv_1x32')[1]['pulse_s']:g} s linear sweep ({10.0 * np.log10(d3['pulse_s'] / build('flank_testauv_1x32')[1]['pulse_s']):.0f} dB less energy than the face's {d3['pulse_s']:g} s at the same level) for short-range trials. No projector is chosen for them either.\n")
    L.append("Scenarios and files for this point: `flank_12km` (one row), `flank_12km_2row` with `configs/deploy/flank_face_2row.yaml`, `flank_12km_3row` with `configs/deploy/flank_vehicle_elevation.yaml`; "
             "`tests/python/test_buildspec.py` runs the stacked-row ones through both engines (image-source paths always; Bellhop when present).\n")
    return L


def possible_angles(d) -> str:
    """Plain words for what two rows report (used wherever the plan used to say "candidates")."""
    e = d["elevation"]
    return (f"with two rows {e['baseline_m']:g} m apart the array cannot tell which of several elevation angles (about {e['repeat_spacing_deg']:.1f}° apart) an echo came from, so it reports the list of possible angles "
            "instead of one; bearing, range and the track are unaffected; the list collapses to one angle when the water depth and the range rule the others out, when a track already has a depth, or with a third row")


def _bands(b):
    return ", ".join(f"{lo:g}–{hi:g} m" if hi > lo else f"{lo:g} m" for lo, hi in b) or "none"


def depth_and_targets() -> list:
    """Surface interference, own depth as a lever, target classes: from flank_depth_planner.json, surface_image_validation.json, flank_12km.json."""
    from gpusonar import depthplan
    P, V, K = (_json(n) for n in ("flank_depth_planner.json", "surface_image_validation.json", "flank_12km.json"))
    L = ["### Surface interference, own depth, and target classes\n"]
    if not P:
        return L + ["**Pending**: `tools/flank_depth_planner.py --shipped` writes `docs/design/flank_depth_planner.json`; it has not been run in this tree.\n"]
    L.append("The owner, on the finding that a ship at 4 m is lost at 12 km with the array at 10 m: \"Well we are an auv so we can change our depth, and in general I want to detect large subsurface movers as well like other xl auvs "
             "and larger. But yes let's add surface reflection loss so we can detect ships\". Three things follow: the surface-reflected path is now in every range figure; own depth is a planned quantity; and the builds are planned "
             "against named target classes. **Every target strength, target depth, speed, environment and operating depth limit below is an assumed placeholder** (`configs/builds/targets/`, `configs/builds/environments/`).\n")
    ph = P["physics"]
    lobe, rows = ph["first_lobe"], {r["own_depth_m"]: r for r in ph["by_own_depth"]}
    r_km, z_ship = ph["range_m"] / 1e3, ph["ship_depth_m"]
    L.append(f"**The surface image (Lloyd mirror).** A source and a target below the surface are joined by the direct path and by the path reflected at the surface, which arrives with the opposite sign. Their sum, each way, is "
             f"|2 sin(2π z₁ z₂ / λR)| of the direct path: nothing at the surface, a first maximum of twice the pressure where own depth × target depth = λR / 4 ({lobe['depth_product_m2']:.0f} m² at {r_km:g} km and a "
             f"{ph['wavelength_m'] * 100:.0f} cm wavelength). The model (`gpusonar.lloyd`) has the surface's roughness (coherent reflection falling with rms wave height, an input of its own), bubble loss at each bounce by a named wind law, "
             "the whole transmitted band, the part a rough surface scatters (kept as power), and, where there is a bottom, the layer's image series. Two-way factor on the echo for a target at "
             f"{z_ship:g} m and {r_km:g} km, dB against the free-field budget (single frequency / all the echo's energy over the band / the peak of the compressed echo, which is what detection uses):\n")
    labels = [k for k in next(iter(rows.values())) if k != "own_depth_m"]
    L.append("| Own depth | " + " | ".join(labels) + " |\n| --- |" + " --- |" * len(labels))
    for z, row in rows.items():
        L.append(f"| {z:g} m | " + " | ".join(f"{row[k]['narrowband_db']:+.1f} / {row[k]['energy_db']:+.1f} / {row[k]['peak_db']:+.1f}" for k in labels) + " |")
    null = rows[min(rows, key=lambda z: abs(z - lobe["first_null_m"]))]["flat"]
    r10 = ph["roughness"][0]
    hk = [k for k in r10 if k.startswith("coherent_reflection_rms_")]
    deep = {t["target_depth_m"]: t for t in ph["by_target_depth"]}
    L.append(f"\n- **Own depth is worth tens of decibels against a near-surface target.** At 10 m the echo is {-rows[10.0]['flat']['peak_db']:.0f} dB down; it crosses the free-field value at {lobe['zero_db_m']:.0f} m and peaks, "
             f"{rows[min(rows, key=lambda z: abs(z - lobe['peak_m']))]['flat']['peak_db']:+.1f} dB, at {lobe['peak_m']:.0f} m.\n"
             f"- **The band fills the nulls between lobes, not the one at the surface.** At the first null below the peak ({lobe['first_null_m']:.0f} m) a single frequency gives {null['narrowband_db']:.0f} dB; the 4–6 kHz sweep gives "
             f"{null['peak_db']:+.1f} dB at the peak and {null['energy_db']:+.1f} dB in energy. Close to the surface the three figures agree: a wider band does not help a shallow array see a shallow target. Beyond a depth product of about "
             f"{ph['band_fills_beyond_depth_product_m2']:.0f} m² the pattern is washed out altogether.\n"
             f"- **Roughness hardly matters at these angles.** At {r_km:g} km the surface path meets the surface at {r10['grazing_deg']:.2f}° (array at 10 m) to {ph['roughness'][-1]['grazing_deg']:.1f}° (at {ph['roughness'][-1]['own_depth_m']:g} m): the coherent reflection is "
             + ", ".join(f"{ph['roughness'][-1][k]:.2f} for {k.split('_')[-1][:-1]} m rms" for k in hk) + f" at the steeper end (the wind law gives {ph['wind_law_rms_height_m']['5']:.2f} m at 5 m/s and {ph['wind_law_rms_height_m']['9.8']:.2f} m at 9.8 m/s; "
             "measured heights did not follow it, so the height is its own input). The incoherent limit, where the surface path carries no fixed phase, leaves the peak at the free-field value and the energy 3 dB a leg above it.\n"
             f"- **Bubbles, by the `apl_1994` law, remove the surface path in a high wind** ({r10['bubble_loss_db_9p8_m_s']:.0f} dB a bounce at {r10['grazing_deg']:.2f}° and 9.8 m/s): the null fills and the lobe's gain goes with it (last column). "
             "That law grows without limit towards grazing and its sources state no range of validity; a target inside the bubble layer is not modelled. Treat that column as a bound, not a prediction.\n"
             "- **A deep target is spared.** Over own depths of " f"{deep[4.0]['own_depths_m'][0]:g}–{deep[4.0]['own_depths_m'][1]:g} m the peak factor ranges over "
             + "; ".join(f"{t['peak_db_lowest']:+.0f} to {t['peak_db_highest']:+.0f} dB for a target at {z:g} m" for z, t in deep.items())
             + ": once the two paths differ by more than the pulse resolves, the direct-then-surface and surface-then-direct echoes arrive together and add (+6 dB), whatever the depth.\n")
    if V:
        ch, big = V["through_chain"], V["largest_difference_db"]
        rows_c = [r for r in ch["rows"] if r["chain_factor_db"] is not None]
        L.append(f"**Checked.** Against the simulator's image-source paths through `run_scenario` on both engines (echo with the surface over echo without, own depth 10–600 m, target 4, 30, 150 m, at 12 and 3 km): within "
                 f"{max(v for k, v in big.items() if k.endswith('peak')):.1f} dB at the peak and {max(v for k, v in big.items() if k.endswith('energy')):.1f} dB in energy, the largest differences in the nulls, where the sweep's taper matters. "
                 f"Through the C++ chain with noise (a strong point at 4 m, 12 km): the detector's SNR against own depth follows the model within {max(abs(r['chain_factor_db'] - r['model_peak_db']) for r in rows_c):.1f} dB over "
                 f"{min(r['model_peak_db'] for r in rows_c):.0f} to {max(r['model_peak_db'] for r in rows_c):+.0f} dB."
                 + (" Against Bellhop, one way at 12 km: " + "; ".join(f"{k.split(' (')[0]}: energy within {v['one_way_energy_difference_db']['largest']:.1f} dB, two-way peak within {v['two_way_peak_difference_db']['largest']:.1f} dB" for k, v in V["bellhop"].items())
                    + " (the largest in the 10 m / 4 m null, where the arrivals file's digits limit Bellhop)." if V.get("bellhop") else " Bellhop was not available for the check.")
                 + f" The projector's depth counts in a null: 1.5 m below the array (the one-row file) is {20 * np.log10(11.5 / 10):.1f} dB there (`tools/surface_image_validation.py`).\n")
        if ch.get("chain_minus_budget_db") is not None:
            gap = -ch["chain_minus_budget_db"]
            det3 = bs.detection(bs.derive(bs.load("flank_face_3x32")))
            det1 = bs.detection(bs.derive(bs.load("flank_face_1x32")))
            L.append(f"**The budget's threshold is the chain's own.** Every margin below is one row's SNR over what the build's detector, as its deployment file sets it, needs for a detection probability of "
                     f"{det3['probability']:g} on one ping (`buildspec.detection`, from `live.budget_threshold_db`): {det1['threshold_db']:.1f} dB for one row on the face, {det3['threshold_db']:.1f} dB of each row with "
                     f"three added ({det1['threshold_high_db']:.1f} and {det3['threshold_high_db']:.1f} dB for {det3['probability_high']:g}). No threshold and no row gain is typed. Source levels are RMS in the simulator and in the "
                     "budget alike (D-102).\n")
            acc = ch.get("accounting")
            if acc:
                tm = acc["terms_db"]
                L.append(f"**The budget against the chain, measured.** Same target, free field, one row, {ch.get('chain_snr_free_field_pings', 3)} pings (`tools/surface_image_validation.py`): the chain's `snr_db` reads "
                         f"{ch['chain_snr_free_field_db']:.1f} dB where the budget says {ch['budget_snr_free_field_db']:.1f} dB, {gap:.1f} dB less. Term by term: the aperture window {tm['aperture_window_db']:+.2f} dB and this echo's "
                         f"place between the map's samples {tm['between_samples_here_db']:+.2f} dB (both already inside the detector's threshold, which holds the mean over places, {acc['between_samples_mean_over_places_db']:+.2f} dB); "
                         f"and three things the budget leaves out, {acc['budget_leaves_out_db']:+.2f} dB together: the sweep's taper with the absorption's slope across the band {tm['taper_and_absorption_slope_db']:+.2f} dB, "
                         f"the noise spectrum's slope across the band {tm['noise_across_band_db']:+.2f} dB, the row's gain across the band {tm['row_gain_across_band_db']:+.2f} dB. Sum {acc['explained_db']:+.2f} dB; "
                         f"unexplained {acc['unexplained_db']:+.2f} dB. **So the margins below are optimistic by about {-acc['budget_leaves_out_db']:.1f} dB for this pulse at this range**, and by nothing else that was found.\n")
    # the plans
    face = P["builds"]
    b3 = face["flank_face_3x32"]["plans"]
    L.append("**Which water is which.** *Non-ducting*: the direct path and the surface image only. It applies where the bottom returns little towards the target: water deep against the range (the bounce meets the bottom above its critical "
             "angle), a soft bottom (silt, clay, mud), or sound bent down onto such a bottom. *Ducted*: shallow against the range over sand or gravel, where many bounces arrive nearly whole; the image series (isovelocity) or Bellhop (with a profile) "
             "then replaces the two-path factor and is worth tens of decibels more than spherical spreading. The planner computes whichever the environment describes and says which it used.\n")
    L.append("**The depth plan** (`tools/flank_depth_planner.py`; three rows on the face, 12 km; margin of one row's SNR over what the build's detector needs, at the LOW end of each class's assumed target strength, worst over the class's depths; own depths "
             f"{b3[next(iter(b3))]['own_depths_m'][0]:g} m to the platform's limit, {b3[next(iter(b3))]['platform_max_depth_m']:g} m (the owner: \"Depth no further than 500m\"), and no closer to the bottom than the clearance, a placeholder):\n")
    L.append("**Which own depth is recommended** (`gpusonar.depthplan.OWN_DEPTH_RULE`; the owner, 2026-12-04, sonar-9c0x): the own depth with the best margin at 12 km, worst over the class's depths; where that best "
             "margin is negative, so that no own depth holds the class at 12 km, the own depth with the largest reach (continuous coverage: every range from the nearest evaluated out to it held; the farthest range held at all is printed beside it where it differs, a single-lobe figure that decides nothing), marked *by reach* with the best-margin depth beside it. How reach is "
             "computed and a worked example: `docs/handoff/EXAMPLES.md`, *Own depth by reach*; `tools/flank_depth_planner.py --build flank_face_3x32 --environment shelf_100m_sand --by-depth xl_auv` prints it.\n")
    L.append("| Water | Class | Free-field margin (Pd) | At 10 m | Recommended own depth | Margin there (Pd) | Own depths that hold it | Reach there |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
    for env_name, pl in b3.items():
        if "skipped" in pl:
            L.append(f"| {env_name} | not run: {pl['skipped']} | | | | | | |")
            continue
        for cname, c in pl["classes"].items():
            if "skipped" in c:
                continue
            r = c["recommended"]
            mp = depthplan.at_range_of_interest(c)
            by_reach = r.get("criterion") == depthplan.CRITERION_REACH
            ten = next((v for k, v in c["at_own_depth"].items() if 9.0 <= float(k) <= 13.0), None)
            L.append(f"| {pl['environment'].get('title', env_name)} | {cname} ({c['ts_db'][0]:+.0f} dB, {c['depth_m'][0]:g}–{c['depth_m'][1]:g} m) | {c['free_field_margin_db']:+.1f} dB ({c['free_field_detection_probability']:.2f}) | "
                     + (f"{ten['margin_db']:+.0f} dB" if ten else "—") + f" | {r['own_depth_m']:g} m" + (" (the deepest searched)" if r["at_the_deepest_searched"] else "")
                     + (f", by reach (best 12 km margin at {mp['own_depth_m']:g} m: {mp['margin_db']:+.1f} dB, reach {_km(mp['reach_m'])} km)" if by_reach else "")
                     + f" | {r['margin_db']:+.1f} dB ({r['detection_probability']:.2f}) | {_bands(r['held_band_m'])} | {_km(r['reach_m'])} km{_lobe(r['reach_m'], r.get('farthest_range_held_m'))} |")
    if (DESIGN / "flank_depth_planner.png").exists():
        L.append("\n![Detection margin against range and own depth](design/flank_depth_planner.png)")
    inside = [c["recommended"]["inside_platform_limit"] for pl in b3.values() if "classes" in pl for c in pl["classes"].values() if "recommended" in c]
    L.append(f"\nEvery recommended depth in the table is inside the platform's limit ({sum(1 for x in inside if x)} of {len(inside)}): the search goes no deeper. Where it says *the deepest searched*, the limit or the bottom clearance is what stopped it "
             "and a deeper array would do better. The limit is also the depth rating the parts list asks of every wet part.\n")
    deep_pl = b3.get("deep_no_bottom_return", {})
    if "classes" in deep_pl:
        ship, both = deep_pl["classes"]["ship"], deep_pl["together"].get("ship + large_submerged")
        sr = ship["recommended"]
        L.append(f"\n- **A ship in non-ducting water wants the array deep.** Best at {sr['own_depth_m']:g} m ({sr['margin_db']:+.1f} dB); held anywhere in {_bands(sr['held_band_m'])}; within 3 dB of the best over {_bands(sr['within_3db_band_m'])}. "
                 f"At 10 m it is {ship['at_own_depth']['10']['margin_db']:+.0f} dB and the reach is {_km(ship['at_own_depth']['10']['reach_m'])} km; the shallowest depth that holds it at 12 km is {ship['shallowest_own_depth_held_m']:g} m.")
        if both:
            L.append(f"- **One depth for the ship and a deep submerged target:** {_bands(both['held_band_m'])}; best {both['best_own_depth_m']:g} m ({both['margin_of_the_weaker_db']:+.1f} dB for the weaker).")
        dv = ship["depth_diversity"]
        L.append("- **Depth diversity.** Pinging at more than one depth (or as the vehicle changes depth) fills what one depth leaves: at the ship's target strength, every target depth from 1 to "
                 f"{dv['deepest_target_m']:g} m at 12 km is held by " + ", then ".join(f"{s['own_depth_m']:g} m ({100 * s['covered_share']:.0f}%)" for s in dv["steps"])
                 + f"; the best single depth covers {100 * dv['one_depth_best_share']:.0f}%. For weaker targets and other waters: the JSON's `depth_diversity`.")
        x = deep_pl["classes"].get("xl_auv")
        if x and "recommended" in x:
            xm = depthplan.at_range_of_interest(x)
            L.append(f"- **The small submerged class is not reached at 12 km at its low figure** ({x['ts_db'][0]:+.0f} dB: {xm['margin_db']:+.1f} dB at best, at {xm['own_depth_m']:g} m, reach {_km(xm['reach_m'])} km there{_lobe(xm['reach_m'], xm.get('farthest_range_held_m'))}; "
                     + (f"recommended by reach: {x['recommended']['own_depth_m']:g} m, reach {_km(x['recommended']['reach_m'])} km{_lobe(x['recommended']['reach_m'], x['recommended'].get('farthest_range_held_m'))}); "
                        if x["recommended"].get("criterion") == depthplan.CRITERION_REACH and x["recommended"]["own_depth_m"] != xm["own_depth_m"] else "the same depth by reach); ")
                     + f"at broadside "
                     f"({x['ts_db'][1]:+.0f} dB assumed) add {x['margin_high_ts_db']:.0f} dB.")
        L.append("- **What depth costs.** The nulls move with the target's depth: the table's last column of the planner (`target_depths_not_held_m`) lists the target depths a chosen own depth leaves uncovered; the bottom limits own depth in shallow "
                 "water (clearance is a parameter); and with a real profile the answer changes (the profile rows above: the same classes through Bellhop). **The plan rests on the water it is given**: isovelocity unless a profile is supplied, "
                 "and every shipped water is illustrative.\n")
    L.append("Rows only move the margin: " + "; ".join(
        f"{name.split('_')[-1]}: ship best {pl['plans']['deep_no_bottom_return']['classes']['ship']['recommended']['margin_db']:+.1f} dB at {pl['plans']['deep_no_bottom_return']['classes']['ship']['recommended']['own_depth_m']:g} m"
        for name, pl in face.items() if "deep_no_bottom_return" in pl.get("plans", {}) and "classes" in pl["plans"]["deep_no_bottom_return"] and name.startswith("flank_face")) + " (non-ducting water).\n")
    stat = {n: v for n, v in face.items() if not n.startswith("flank_face")}
    if stat:
        L.append("**The static array's hanging depth is the same choice.** At the end of each build's own receive window, non-ducting water / 100 m over sand, the ship class: " + "; ".join(
            f"`{n}` ({_km(v['range_of_interest_m'])} km): " + " / ".join(
                (f"{v['plans'][e]['classes']['ship']['recommended']['own_depth_m']:g} m ({v['plans'][e]['classes']['ship']['recommended']['margin_db']:+.0f} dB)" if "classes" in v["plans"].get(e, {}) else "—")
                for e in ("deep_no_bottom_return", "shelf_100m_sand")) for n, v in stat.items())
            + ". Their specs hang or run them at " + ", ".join(f"{v.get('spec_depth_m') or v.get('trial_own_depth_m'):g} m" for v in stat.values()) + " today (placeholders).\n")
    # target classes
    L.append("**Target classes** (`targets:` in a build spec). The owner wants large subsurface movers as well as ships. Three classes are shipped as examples, each marked `assumed`:\n")
    L.append("| Class | Target strength used: low to high | Depths | Speeds | Where the figure comes from |\n| --- | --- | --- | --- | --- |")
    for c in P["classes"]:
        L.append(f"| `{c['name']}`: {c.get('title', '')} | {c['ts_db'][0]:+.0f} to {c['ts_db'][1]:+.1f} dB (**{c['status']}**) | {c['depth_m'][0]:g}–{c['depth_m'][1]:g} m | "
                 + (f"{c['speed_m_s'][0]:g}–{c['speed_m_s'][1]:g} m/s" if c.get("speed_m_s") else "—") + f" | {c.get('note', '')} |")
    L.append("\nNo measured target strength of a ship, an unmanned vehicle or a submarine is cited in this repository; these are placeholders for the owner to replace. What can be computed is the geometric-acoustics figure of a bare rigid "
             "cylinder (the simulator's own glint model, band-averaged over 4–6 kHz, seen from 12 km):\n")
    asp = [a["aspect_deg"] for a in next(iter(P["cylinders"].values()))["by_aspect"]]
    L.append("| Diameter × length | " + " | ".join("broadside" if a == 0 else ("end-on" if a == 90 else f"{a:g}°") for a in asp) + " | Broadside lobe | Far field beyond |\n| --- |" + " --- |" * (len(asp) + 2))
    for label, cy in P["cylinders"].items():
        L.append(f"| {label} | " + " | ".join(f"{a['ts_db']:+.0f}" for a in cy["by_aspect"]) + f" | {cy['broadside_lobe_deg']:.2f}° | {_km(cy['far_field_beyond_m'])} km |")
    big = P["cylinders"][list(P["cylinders"])[-1]]
    L.append(f"\n(dB re 1 m.) A smooth cylinder is strong only within a fraction of a degree of broadside and end-on, and tens of decibels lower in between. A long hull is inside its own far-field distance at sonar ranges: the largest reads "
             f"{big['by_aspect'][0]['ts_db']:+.1f} dB at 12 km against {big['broadside_far_field_db']:+.1f} dB in the far field. **A real hull is not this**: a sail, fins and a tapered stern raise the figure off broadside, and a coating can lower "
             "it everywhere. The table sizes a study; it predicts no vehicle.\n")
    if K and K.get("class_cases"):
        C = K["class_cases"]
        L.append(f"**Through the chain** (`tools/flank_12km_study.py --classes`; C++ chain, each row count's deployment file as shipped, so **no sound-speed profile knowledge**; six pings; planned own depths {C['planned_own_depths_m']['ship']:g} m "
                 f"for the ship and {C['planned_own_depths_m']['both']:g} m for both classes; the submerged mover is {C['mover']['target_strength_db']:g} dB as a whole at {C['mover']['depth_m']:g} m and {C['mover']['speed_m_s']:g} m/s, inside its class's assumed range):\n")
        L.append("| Case | Rows | Detected on | Median SNR | Track confirmed at ping | Class | Speed error | Heading error | Depth reported (truth) | Truth within two sigma | Pings with several possible elevations |\n"
                 "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for label, by in C["cases"].items():
            for rows_ in sorted(by):
                v = by[rows_]
                if v.get("error"):
                    L.append(f"| {label} | {rows_} | failed: {v['error'][:70]} | | | | | | | | |")
                    continue
                t = v.get("track")
                dep = (f"{t['depth_m']:.0f} ± {t['depth_sigma_m']:.0f} m ({v['true_depth_m']:g} m)" if t and t.get("depth_m") is not None else "none")
                L.append(f"| {label} | {rows_} | {v['pings_detected']} of {v['pings']} | " + (f"{v['median_snr_db']:.1f} dB" if v["median_snr_db"] is not None else "—") + f" | {v['track_confirmed_at_ping'] or '—'} | "
                         + (f"{t['kind']} | {t['speed_error_m_s']:+.1f} m/s | {t['heading_error_deg']:+.1f}° | {dep} | " + ("—" if t["true_depth_within_two_sigma"] is None else ("yes" if t["true_depth_within_two_sigma"] else "**no**"))
                            if t else "no track | | | | ") + f" | {v['pings_with_several_possible_elevations']} |")
        if C.get("not_run"):
            L.append("\nNot run: " + "; ".join(C["not_run"]) + ".")
        L.append("\n(A detection is counted as the target's when the ranges it covers reach the straight-line range to the target within 20 m: the chain's detector reports one detection for a group of arrivals, at their energy-weighted mean range. "
                 "With two rows the generated deployment file keeps each detection at the row's own range and bearing (`elevation.correct_bearing: false`): placed with a wrongly picked elevation angle, detections jumped by up to a kilometre "
                 "at 12 km and the track broke.)")
        L.append("\nThe ship is lost with the array at 10 m and held at the planned depth; the submerged mover is tracked and classed as a mover at 6 and 12 km with nothing known of the sound-speed profile; the depth it reports then carries a sigma of "
                 "kilometres at 12 km, which is the honest figure. " + _cylinder(C) + "\n")
    return L


def without_a_profile(d2, d3) -> list:
    """What is available with no sound-speed profile at all, and what a dive adds: the owner's rule that a dive is never a requirement."""
    S2 = bs.measured_timings().get("stage2") or {}
    summ = (S2.get("profile_ladder") or {}).get("summary") or {}
    L = ["**With no sound-speed profile at all.** The owner: \"We can dive but it should [not] be a requirement to get a track of a subsea mover.\" It is not. With nothing but the gradient prior or the vehicle's local sound speed (the bottom "
         "rungs of the profile ladder) the system gives: range; bearing (with the cone correction); range rate, speed and heading from the track; mover against multipath; the elevation angle at the array with its sigma; whether the target is "
         "above or below the vehicle; which arrival of a group came first; how the elevation changes along the track; and a depth with an honest, wide sigma and the name of the rung it rests on (`depth_profile_source`). "
         "Track initiation, confirmation and the `mover` class use bearing, range and their history only: nothing in the tracker or the classifier waits for a depth, a profile or a single elevation "
         "(`detect.py`: a detection without a depth still starts and confirms a track; only the track's depth is withheld until a detection offers one). "
         f"That holds for two rows as well, where {possible_angles(d2)}. The generator's `submerged` self-test and the class cases above hold the software to it.\n",
         "**What a dive adds (optional).** Only \"depth in metres with a small sigma at several kilometres\" needs a profile covering the water between vehicle and target."]
    if summ:
        keys = list(summ)
        r6 = "6000"
        L[-1] += (" The stage-2 study (`docs/design/flank_stage2.json`, illustrative profiles): median depth error at 6 km by rung: " + "; ".join(f"{k}: {summ[k][r6]['median_abs_error_m']:.1f} m" for k in keys if r6 in summ[k]) + ".")
    L[-1] += (" So a dive through the water column before a search, and again when the water changes, is a step in the operating checklist marked optional; for the static array, a cast at deployment. The depth planner says which it used: "
              "isovelocity water unless the environment carries a profile.\n")
    return L


def parts_section() -> list:
    import parts_list
    cols = parts_list.stage_columns()
    L = ["### Parts list\n",
         "Generated from the stage files (`tools/parts_list.py`; the full table with every requirement, what fixes it and the plan's own words: `design/flank_parts.md`). Status: `chosen` = named in the owner's plan or by the owner;\n"
         "`specified, not chosen` = the design says what it must do; `unconfirmed` = needed, not yet specifiable. No part number, price, weight or power draw is invented.\n"]
    md = parts_list.markdown(cols, heading="####")
    cut = next(i for i, x in enumerate(md) if x.startswith("#### What the design asks"))
    L += md[:cut]
    L.append("**Where the plan and the files disagree** (findings, not changes):\n")
    L += [f"- {x}" for x in parts_list.findings(cols[-1][1])]
    L.append("\n![hardware, three rows on the face](design/build_face_3x32_hardware.png)\n\n![one ping, three rows on the face](design/build_face_3x32_timing.png)\n\n"
             "The same two diagrams for every stage: `design/build_<stage>_hardware.png`, `_timing.png` (`tools/build_diagrams.py`).\n")
    return L


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__ + "\nRun on its own, it prints the first four sections (writes nothing).",
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    for fn in (staged_plan, row_modules, projector_options, twelve_km):
        print("\n".join(fn()))
