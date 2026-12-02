#!/usr/bin/env python3
"""From a build spec to everything needed to simulate the build and to run it on hardware.

    tools/build_from_spec.py SPEC --validate             # check the spec: errors and warnings, nothing written
    tools/build_from_spec.py SPEC --out DIR              # generate (deterministic: the same spec gives the same files)
    tools/build_from_spec.py SPEC --out DIR --self-test  # ... then simulate, run the chain on both engines, check the truth
    tools/build_from_spec.py --write-shipped             # the shipped builds' sonar and deployment files into configs/
    tools/build_from_spec.py --check-shipped             # fail if those files are not what the specs generate

SPEC is a name under configs/builds/ or a path. Fields: docs/REFERENCE_DESIGN.md. In DIR:

    configs/sonars/<name>.yaml, <name>_clocks.yaml       the sonar (extends a shipped base where the spec names one)
    configs/deploy/<name>.yaml                           the deployment file for tools/sonar_live.py
    configs/scenarios/<build>_{free,shallow,rehearsal,passing,passive}.yaml    simulated trials, each with its truth
    chain.options, listen.options, COMMANDS.txt          the same settings for the standalone C++ program build/bin/sonar_live
    template.h5                                          with --template: the C++ program's template record (large for a long window)
    diagrams/build_<name>_{hardware,timing}.png          tools/build_diagrams.py
    parts.md, performance.json, BUILD.md                 parts list, expected performance, bring-up checklist and self-test list
    self_test.json                                       with --self-test: what was run and what it found

To use the generated files without copying them: GPUSONAR_CONFIG_PATH=DIR/configs tools/sonar_live.py DIR/configs/deploy/<name>.yaml ...

Self-tests (each simulated trial through the Python chain and the C++ chain, host backend):
    free       range and bearing of every target; with rows, its depth (two rows: the true elevation among the candidates)
    shallow    the same with surface and bottom echoes; on every ping the true depth within two of the stated sigma, and the sigma saying something
    rehearsal  raw samples at the boards' rate, every board on its own clock: the boards synchronise; range, bearing, depth
    passing    one mover, its speed
    passive    the radiating sources' bearings, the sonar silent
    stream     pings as board blocks through both assemblers and over UDP loopback at the build's channel count
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))

from gpusonar import buildspec as bs  # noqa: E402
from gpusonar import config  # noqa: E402
from gpusonar import elevation  # noqa: E402

KINDS = ("free", "shallow", "rehearsal", "passing", "submerged", "passive", "stream")
CRITERIA = {
    "free": "every target: range within 3 m (of the truth displaced by a hyperbolic sweep's predicted range bias, f_stop T / B per m/s of range rate: D-256), bearing within 1 deg, in both engines; three or more rows: depth within 3 m + 0.3% of range; two rows: the true elevation within 0.5 deg of the reported one or of a listed candidate; "
            "rows, on every ping: the true depth within two of the depth's stated sigma, and the multipath term of that sigma no more than 3 m + 0.3% of range (nothing shares the range cell in free field)",
    "shallow": "the target: the detection's first arrival within 6 m of the target's range (a detection is the direct echo and the bounces behind it, reported at their energy-weighted range: "
               "that range and the detection's extent are recorded, not judged), bearing within 1 deg; rows, on every ping: the true depth within two of the depth's stated sigma "
               "(an ambiguous elevation: the truth within that of the depth of a listed candidate, each folded at the boundaries as the chain folds the reported one), and the sigma's multipath term no wider than the distance from the reported depth to the farther end of the water column. "
               "Where direct, surface and bottom echoes share the range cell the rows read a boundary and the depth cannot be right: what is checked is that the report says so",
    "rehearsal": "the boards synchronise (ok, worst residual under 1 us) when the build has board clocks; first arrival within 6 m, bearing within 1 deg; rows: depth as in shallow, with the attitude the platform had",
    "passing": "at least one track of kind mover, speed within 1 m/s of the truth, in both engines",
    "submerged": "a submerged mover of the spec's first submerged target class, with NO sound-speed profile and no water depth given to the chain (the deployment file's gradient prior only): "
                 "a track of kind mover, speed within 1 m/s and heading within 15 degrees of the truth; with rows, any depth the track reports has the true depth inside two of its sigmas, "
                 "and the track exists even when every detection lists several possible elevations. Skipped when the spec names no submerged target class",
    "passive": "both sources within 1 deg of their bearings in at least 80% of the frames, on the Eigen path and on the kernel path (a row of more than 64: the kernels refuse, skipped and said so)",
    "stream": "both assemblers and the UDP loopback return every sample within half a count; no sample lost",
}


def generate(spec: dict, out: Path, template: bool = False, diagrams: bool = True) -> dict:
    """Write everything for one build under `out`; return {path: what}."""
    warnings = bs.check(spec)
    out = Path(out)
    written = {}
    for rel, text in bs.files(spec).items():
        p = out / "configs" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        written[str(p.relative_to(out))] = "config"
    d = bs.derive(spec)
    perf = bs.performance(d)
    n = bs.names(spec)
    # The standalone C++ program: the chain section as key=value options.
    import sonar_live
    from gpusonar.live import cpp_chain_options, sync_reference
    deploy = bs.deploy_config(spec)
    config.add_config_dir(out / "configs")
    try:
        table_record = None
        if deploy["chain"].get("coverage") is not None:     # the coverage picture's detection-probability table needs the sonar's (empty) ping
            from gpusonar.sim import make_pose
            from gpusonar.sonar import SonarModel
            table_record = SonarModel.load(deploy["source"]["sonar"]).make_record(make_pose())
        opts = _options(deploy["chain"], table_record, deploy)
        del table_record
        (out / "chain.options").write_text("".join(f"{k}={v}\n" for k, v in opts.items()))
        lo = bs.listen_options(spec)
        (out / "listen.options").write_text("".join(f"{k}={v:g}\n" if isinstance(v, float) else f"{k}={v}\n" for k, v in lo.items()))
        net = deploy["source"]["port"]
        cmds = ["# Commands for this build. GPUSONAR_CONFIG_PATH lets the tools find the generated sonar and scenario files.",
                f"export GPUSONAR_CONFIG_PATH={out}/configs", "",
                "# 1. simulate a trial and run the chain on it (add --engine cpp for the C++ chain):",
                f"tools/sonar_live.py {out}/configs/deploy/{n['deploy']}.yaml --scenario {spec['build']}_rehearsal --out run/", "",
                "# 2. rehearse ashore: the same pings sent as board blocks over UDP to the configured source:",
                f"tools/sonar_live.py {out}/configs/deploy/{n['deploy']}.yaml --emulate {spec['build']}_rehearsal --port 0 --out run/", "",
                "# 3. on the platform, from the boards:",
                f"tools/sonar_live.py {out}/configs/deploy/{n['deploy']}.yaml", "",
                "# 4. the standalone C++ program with the same settings (write the template record first: --template here, or",
                f"#    tools/sonar_live.py {out}/configs/deploy/{n['deploy']}.yaml --export-template template.h5):",
                f"build/bin/sonar_live --udp {net} --template {out}/template.h5" + (f" --nav-port {deploy['nav']['port']}" if deploy["nav"].get("port") else "")
                + f" --recording '{deploy['output']['recording']}' --report '{deploy['output']['report']}' --report-udp {deploy['output']['report_udp'][0]}:{deploy['output']['report_udp'][1]}"
                + f" --options {out}/chain.options", "",
                "# 5. listening without transmitting (passive bearings" + (", with elevations" if d["rows"] > 1 else "") + "):",
                f"build/bin/sonar_live --udp {net} --template {out}/template.h5 --listen --band {lo['f_low']:g} {lo['f_high']:g} --recording listen.h5 --report listen.jsonl --options {out}/listen.options"]
        (out / "COMMANDS.txt").write_text("\n".join(cmds) + "\n")
        if template:
            sonar_live.export_template(deploy, str(out / "template.h5"))
            written["template.h5"] = "template record"
        assert cpp_chain_options(deploy["chain"], sync_reference(deploy["chain"]))      # every key is one the chain takes
    finally:
        config.remove_config_dir(out / "configs")
    if diagrams:
        import build_diagrams
        for p in build_diagrams.draw_build(d, out / "diagrams", n["sonar"], spec.get("title")):
            written[str(p.relative_to(out))] = "diagram"
    import parts_list
    timings = bs.measured_timings()
    (out / "parts.md").write_text("\n".join([f"# Parts list: {spec.get('title', spec['build'])}\n",
                                             "Generated by `tools/build_from_spec.py` (`tools/parts_list.py`). Status words and rules: `docs/design/popoto_parts.md`.\n"]
                                            + parts_list.markdown([(spec.get("stage", spec["build"]), d)], timings)) + "\n")
    (out / "performance.json").write_text(json.dumps({"build": spec["build"], "derived": _plain(d), "performance": perf}, indent=2) + "\n")
    (out / "BUILD.md").write_text(build_md(spec, d, perf, warnings, out))
    for name in ("chain.options", "listen.options", "COMMANDS.txt", "parts.md", "performance.json", "BUILD.md"):
        written[name] = "generated"
    return written


def _options(chain: dict, record=None, deploy: dict | None = None) -> dict:
    """The chain section (and, given the whole deployment file, the program's own settings: board stream, navigation)
    as the key=value settings of build/bin/sonar_live: `gpusonar.live.program_options`, the one mapping that
    `--export-template` prints too. `record`: the sonar's template, for the coverage picture's detection-probability table."""
    from gpusonar.live import program_options
    return program_options(chain, record, deploy)


def _plain(d: dict):
    def conv(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if isinstance(v, dict):
            return {str(k): conv(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        return v
    return conv({k: v for k, v in d.items() if k not in ("positions", "row_of", "channel_board", "sonar_config")})


def build_md(spec: dict, d: dict, perf: dict, warnings: list, out: Path) -> str:
    """The build's own page: numbers, expected performance, what is unconfirmed, bring-up checklist, self-tests."""
    n = bs.names(spec)
    el = d["elevation"]
    static = spec["platform"]["kind"] == "static"
    L = [f"# {spec.get('title', spec['build'])}\n",
         f"Generated by `tools/build_from_spec.py` from the spec `{spec['build']}`. Every number is arithmetic on the spec (`gpusonar/buildspec.py`) or a measurement file named beside it.\n",
         "![hardware](diagrams/build_%s_hardware.png)\n\n![timing](diagrams/build_%s_timing.png)\n" % (n["sonar"], n["sonar"]),
         "## What it is\n", "| | |\n| --- | --- |",
         f"| Hydrophones | {d['rows']} × {d['per_row'][0]} = {d['channels']}, {d['pitch_m'] * 100:.1f} cm apart ({d['pitch_wavelengths_top']:.2f} wavelengths at {d['band_hz'][1] / 1e3:g} kHz), rows {d['row_length_m']:.2f} m long"
         + (f", at {', '.join(f'{h:+.2f}' for h in d['heights_m'])} m" if el else "") + " |",
         f"| Boards | {d['n_boards']} of {d['inputs_per_board']} inputs; {d['sample_rate_hz'] / 1e3:g} kHz, {d['adc_bits']} bit; {d['rate_total_bit_s'] / 1e6:.1f} Mbit/s in all |",
         f"| Transmit | {d['band_hz'][0] / 1e3:g}–{d['band_hz'][1] / 1e3:g} kHz, {d['pulse_s']:g} s, {d['source_level_db']:g} dB re 1 µPa at 1 m; nothing inside {d['blind_range_m']:g} m |",
         f"| Receive window | {d['window_m'][0]:g}–{d['window_m'][1]:g} m: a ping every {d['ping_interval_s']:.2f} s at the shortest, {d['record_bytes_per_ping'] / 1e6:.0f} MB recorded a ping |",
         *([f"| Short-range mode | {d['short_range']['pulse_s']:g} s (blind inside {d['short_range']['blind_range_m']:g} m), window {d['short_range']['window_m'][0]:g}–{d['short_range']['window_m'][1]:g} m, 1 after every {d['short_range']['every']} long ping(s) ({d['short_range']['short_ping_interval_s']:.2f} s slot, {d['short_range']['cycle_s']:.2f} s cycle, {100.0 * d['short_range']['long_rate_fraction']:.0f}% of long rate) |"] if d.get("short_range") else []),
         f"| Direct sound | {d['direct']['level_db']:.0f} dB re 1 µPa at the nearest hydrophone ({d['direct']['nearest_m']:.2f} m): {d['direct']['over_full_scale_db']:+.0f} dB against the inputs' full scale |",
         "\n## Expected performance\n", f"Assumptions: {perf['assumptions']}.\n", "| | |\n| --- | --- |",
         f"| Beam at broadside | {perf['beamwidth_deg']:.1f}° |",
         f"| Row's gain against sea noise / against the boards' own noise | {perf['gain_isotropic_noise_db']:.1f} / {perf['gain_uncorrelated_noise_db']:.1f} dB |",
         f"| One row's SNR the chain's detector needs, as deployed | {perf['detection']['threshold_db']:.1f} dB for a detection probability of {perf['detection']['probability']:g} on one ping, "
         f"{perf['detection']['threshold_high_db']:.1f} dB for {perf['detection']['probability_high']:g}" + (f" (the {d['rows']} rows added as power are in it: worth {perf['rows_detection_gain_db']:.1f} dB over one row)" if d["rows"] > 1 else "") + " |",
         f"| Noise-limited reach, ship (+25 dB) / small (+5 dB) | {perf['reach_ship_m'] / 1e3:.1f} / {perf['reach_small_m'] / 1e3:.1f} km at a detection probability of {perf['detection']['probability']:g}; "
         f"{perf['reach_ship_high_m'] / 1e3:.1f} / {perf['reach_small_high_m'] / 1e3:.1f} km at {perf['detection']['probability_high']:g} |",
         "| One row's SNR, margin and detection probability, ship | " + "; ".join(f"{float(r) / 1e3:g} km: {perf['row_snr_db']['ship'][r]:.1f} dB, {perf['margin_db']['ship'][r]:+.1f} dB, {perf['detection_probability']['ship'][r]:.2f}"
                                                                                  for r in perf["row_snr_db"]["ship"] if float(r) > d["blind_range_m"]) + " |",
         f"| Range resolution | {perf['range_resolution_m']:.3f} m before windowing |",
         f"| Steering with no grating lobe | ±{perf['grating_lobe_free_steering_deg']:.0f}° |"]
    if el:
        e = perf["elevation"]
        L += [f"| Elevation, one sigma at 13 / 20 / 30 dB a row | " + " / ".join(f"{e['sigma_deg'][k]:.2f}°" for k in ("13.0", "20.0", "30.0")) + " |",
              "| Repeats of the elevation response | " + (f"every {e['repeat_spacing_deg']:.1f}° at the band centre; highest inside ±30°: {e['highest_repeat_db']:.1f} dB" if e["repeat_spacing_deg"] else "none") + " |",
              f"| Clock agreement between rows for {e['clock_error_deg']:g}° | {e['clock_us_for_error']:.2f} µs |",
              f"| A row 1 mm out of plane | {e['deg_per_mm_out']:.3f}° |"]
        L.append(f"\nDepth, one sigma, ship-sized target (roll known to {perf['depth_budget_inputs']['roll_sigma_deg']:g}°, gradient unknown by {perf['depth_budget_inputs']['gradient_sigma_per_s']:g} /s):\n\n"
                 "| Range | from noise | from roll | from the unknown gradient | total |\n| --- | --- | --- | --- | --- |")
        for r, v in perf["depth_sigma_ship_m"].items():
            L.append(f"| {float(r) / 1e3:g} km | " + ("not detected | | | |" if v is None else f"{v['from_noise_m']:.1f} m | {v['from_roll_m']:.1f} m | {v['from_gradient_m']:.0f} m | {v['total_m']:.0f} m |"))
        L.append(f"\nMultipath: {perf['multipath_note']}.")
    L.append("\n## Not confirmed\n")
    L.append("From the spec (every value not listed under a section's `confirmed`), as carried into the generated files:\n")
    flags = bs.sonar_config(spec)["unconfirmed"] + bs.deploy_config(spec)["unconfirmed"] + (["receive.boards", "receive.reference"] if bs.needs_sync(spec) else [])
    L.append(", ".join(f"`{f}`" for f in flags) + ".\n")
    if warnings:
        L.append("Validator warnings:\n")
        L += [f"- `{w.where}`: {w.message}" for w in warnings]
    L.append("\n## Bring-up checklist\n")
    steps = ["Ashore, simulated: `--self-test` passes (below). Read `self_test.json`: the measured errors, not just pass or fail.",
             f"Ashore, emulated stream: command 2 of `COMMANDS.txt` (the rehearsal's pings as board blocks over UDP into the deployment file). The report must match command 1's.",
             "Boards on the bench, no water: the stream arrives on the configured port, no lost blocks, every channel's RMS and spectrum as expected (`tools/inspect_tap.py` on the recording); a tone injected at one input appears on that channel only: this checks the channel-to-board map.",
             ]
    if bs.needs_sync(spec):
        need = f"{el['clock_us_for_error']:.2f} µs between rows" if el else f"{d['alignment_tolerance_us']:.1f} µs"
        steps.append(f"Synchronisation on the bench: with the reference wired to every board, the report's `sync.worst_residual_us` must be under {need}. Swap two reference lines: the residual must not change (it would be the lines, not the clocks).")
    steps += [f"Projector on, in water, at the lowest level first: record one ping and look at the raw samples of the nearest hydrophone for clipping during the pulse and for how long after it the channel is disturbed "
              f"(expected from the files: {d['direct']['over_full_scale_db']:+.0f} dB against full scale at full level). The first usable range follows from that, not from the pulse length alone.",
              "A known target (or a transponder) at a surveyed range and bearing: range, bearing, SNR against the link budget above. A shortfall of more than a few dB is sensitivity, source level or noise: measure each (below).",
              ]
    if d["rows"] > 1:
        steps += ["Each row alone (`chain.dead_channels` naming the others): the same detections from every row. A row that differs is miswired or misplaced.",
                  "Row offsets: a source at three known depths at two or three bearings; `calibrate.estimate_channel_errors(..., planar=False)`; store the result with the sonar.",
                  "Elevation: the same source; `depth_m` against its depth, level and " + ("with the frame tilted" if static else "rolled 5°") + ". An error that follows the roll is the attitude source or its time stamp.",
                  ]
        if d["rows"] == 2 and el["repeat_spacing_deg"]:
            steps.append(f"Two rows: the candidates (`elevation_alternatives_deg`) are {el['repeat_spacing_deg']:.1f}° apart; with the site's water depth typed in or sent by navigation, `sector_from_depth` must leave the right one.")
    steps.append("Operating depth: `tools/popoto_depth_planner.py " + spec["build"] + "` for the water and the targets of the day (water depth, bottom, sea state or wave height, a profile if there is one). "
                 + ("The frame's hanging depth is that choice." if static else "Own depth is a lever: against a target near the surface in water that does not duct, tens of decibels.")
                 + " The answer rests on the water it is given; say which.")
    steps.append("OPTIONAL, never a precondition: " + ("a sound-speed cast at deployment" if static else "a dive through the water column before a search, and again when the water changes")
                 + ", so that the chain has a profile covering the water between the array and a target. It improves only the depth in metres at range. Detection, bearing, range, the track, its speed and heading, "
                 "mover against multipath, the elevation angle and whether the target is above or below are all available without it (the `submerged` self-test checks exactly that), and the depth then comes with a wide, honest sigma "
                 "and the name of what it rests on (`depth_profile_source`).")
    steps.append("Feed back: every measured value replaces its assumption in the spec and moves to `confirmed`; generate again and re-run the self-tests (docs/REFERENCE_DESIGN.md, step 7).")
    L += [f"{i + 1}. {s}" for i, s in enumerate(steps)]
    L.append("\n## Self-tests and their pass criteria\n")
    L.append(f"`tools/build_from_spec.py {spec['build']} --out {out} --self-test`\n")
    L += [f"- **{k}**: {v}." for k, v in CRITERIA.items()]
    return "\n".join(L) + "\n"


# --- self-tests ---------------------------------------------------------------------------------------

def _run(records, chain, engine):
    from gpusonar.live import LiveChain
    with LiveChain(dict(chain, engine=engine, backend="host")) as live:
        return live.run([r.copy() for r in records])


def _range_of(det, first_arrival=False) -> float:
    """The range a detection is checked at: `range_m` is the leading-edge first arrival (`cfar.range_estimate: first`,
    D-158) with pulse-edge (`D-280`) and ownship range-Doppler (`sonar-o6tv`) corrections applied (`first_range_m` is
    the raw map cell centre without range-Doppler)."""
    (void_first := first_arrival)  # noqa: F841  kept in signature for callers
    return float(det["range_m"])


def _nearest(report, target, first_arrival=False):
    own = np.asarray(report["ownship_xyz"])
    rng = float(np.linalg.norm(np.asarray(target) - own))
    hits = [x for x in report["detections"] if x["snr_db"] is not None]
    if not hits:
        return None, own, rng
    near = [x for x in hits if abs(_range_of(x, first_arrival) - rng) < 8.0]
    if near:
        # Several arrivals of one target (surface and bottom bounces) can lie within a few metres: the direct one is the
        # nearest to the true range among those within 10 dB of the strongest.
        top = max(x["snr_db"] for x in near)
        near = [x for x in near if x["snr_db"] >= top - 10.0]
    return (min(near or hits, key=lambda x: abs(_range_of(x, first_arrival) - rng))), own, rng


def _check_target(report, target, rows, allowance_deg, look_sign=1.0, range_tolerance=3.0, first_arrival=False, bias_per_m_s=0.0, own_velocity=None):
    """Errors of the detection nearest one target, and whether they pass. `first_arrival`: kept for bounded trials where
    `mean_range_error_m` and `extent_m` are recorded beside `range_error_m`. `bias_per_m_s`: 0 by default now that the
    chain's default `range_doppler: full` removes the HFM and LFM ownship coupling directly (`sonar-o6tv`)."""
    det, own, rng = _nearest(report, target, first_arrival)
    if det is None:
        return {"found": False, "ok": False}
    bearing = float(np.degrees(np.arctan2(target[0] - own[0], look_sign * (target[1] - own[1]))))
    out = {"found": True, "range_error_m": _range_of(det, first_arrival) - rng, "bearing_error_deg": det["bearing_deg"] - bearing, "snr_db": det["snr_db"]}
    if first_arrival:
        out["mean_range_error_m"], out["extent_m"] = det["range_m"] - rng, det.get("extent_m")
    bias = 0.0
    if bias_per_m_s and own_velocity is not None:
        u = (np.asarray(target, dtype=float) - own) / rng
        bias = float(bias_per_m_s * -(np.asarray(own_velocity, dtype=float) @ u))
        out["predicted_range_bias_m"] = bias
    ok = abs(out["range_error_m"] - bias) <= range_tolerance and abs(out["bearing_error_deg"]) <= 1.0
    if rows > 1:
        true_el = float(np.degrees(np.arcsin((own[2] - target[2]) / rng)))
        out["true_depth_m"], out["true_elevation_deg"] = float(target[2]), true_el
        out["depth_m"], out["elevation_deg"] = det.get("depth_m"), det.get("elevation_deg")
        out["ambiguous"] = bool(det.get("elevation_ambiguous"))
        cands = [e for e in [det.get("elevation_deg")] + list(det.get("elevation_alternatives_deg") or []) if e is not None]
        out["candidates_deg"] = cands
        if not cands:
            ok = False
        elif out["ambiguous"]:
            out["candidate_error_deg"] = min(abs(e - true_el) for e in cands)
            ok = ok and out["candidate_error_deg"] <= max(0.5, allowance_deg)
        else:
            out["depth_error_m"] = det["depth_m"] - target[2] if det.get("depth_m") is not None else None
            ok = ok and out["depth_error_m"] is not None and abs(out["depth_error_m"]) <= 3.0 + (rng * np.sin(np.radians(allowance_deg)) if allowance_deg else 0.003 * rng)
    out["ok"] = bool(ok)
    return out


def _hfm_bias_per_m_s(spec: dict) -> float:
    """0.0: the deployed chain corrects HFM and LFM range-Doppler by default (`sonar-o6tv`; explicit `range_doppler: off` keeps the raw lag)."""
    if (spec.get("operation") or {}).get("range_doppler") == "off":
        wf = spec["projector"]["waveform"]
        if wf.get("type") == "hfm":
            from gpusonar import doppler as dop
            f_lo, f_hi = (float(x) for x in spec["projector"]["band_hz"])
            return float(dop.hfm_range_factor(f_lo, f_hi, float(wf["duration_s"])))
    return 0.0


DEPTH_SIGMAS = 2.0      # a depth is honest when the truth lies within this many of its own stated sigma


def _check_depth(report, target, water_depth, look_sign=1.0) -> dict | None:
    """Whether one ping's depth of a target is HONEST: the truth within DEPTH_SIGMAS of the sigma the chain states for it
    (an ambiguous elevation: the depth of one of its candidates within that, D-143), and the sigma's multipath term (`depth_unresolved_sigma_m`)
    not so wide that it says nothing. With boundaries (`water_depth`) the term may not exceed the distance from the
    reported depth to the farther end of the water column; without them nothing can share the range cell, so it must
    stay inside the free-field allowance of 3 m + 0.3 % of the range. None: the ping has no detection of the target."""
    det, own, rng = _nearest(report, target, bool(water_depth))        # with boundaries: by the detection's first arrival (`_range_of`)
    if det is None or abs(_range_of(det, bool(water_depth)) - rng) > 8.0:
        return None
    true_el = float(np.degrees(np.arcsin((own[2] - target[2]) / rng)))
    out = {"true_depth_m": float(target[2]), "depth_m": det.get("depth_m"), "depth_sigma_m": det.get("depth_sigma_m"), "elevation_deg": det.get("elevation_deg"),
           "ambiguous": bool(det.get("elevation_ambiguous")), "multipath_sigma_m": det.get("depth_unresolved_sigma_m"),
           "multipath_limited": det.get("depth_multipath_limited")}
    if det.get("depth_m") is None or not det.get("depth_sigma_m"):
        out["honest"] = False
        return out
    sigma = float(det["depth_sigma_m"])
    if out["ambiguous"]:
        # Judged by DEPTH, as an unambiguous one is (D-143). A candidate elevation is an arrival angle, and with boundaries
        # an arrival may be a bounce: the chain's depth for it is the straight line down the detection's range from the
        # array, folded at the surface and the sea bed (gpusonar/live.py, elevation.fold_depth). Comparing the angle with
        # the direct path's instead failed a correct fold of a bounce. The chosen candidate keeps the chain's own depth;
        # the others are folded here the same way (straight rays: a profile's ray bending is not redone), and how far
        # that recomputation is from the chain's depth for the chosen one is recorded.
        cands = [e for e in [det.get("elevation_deg")] + list(det.get("elevation_alternatives_deg") or []) if e is not None]
        out["candidate_error_deg"] = min(abs(e - true_el) for e in cands)          # a record, no longer judged
        slant = float(det["range_m"])

        def depth_of(el_deg):
            image = float(own[2]) - slant * float(np.sin(np.radians(el_deg)))
            return float(elevation.fold_depth(image, water_depth)[0])
        depths = [float(det["depth_m"])] + [depth_of(e) for e in cands[1:]]
        out["candidate_depths_m"] = depths
        out["chosen_depth_recomputed_error_m"] = depth_of(cands[0]) - float(det["depth_m"])
        out["depth_error_m"] = min((d - float(target[2]) for d in depths), key=abs)
        out["depth_error_sigmas"] = abs(out["depth_error_m"]) / sigma
        within = out["depth_error_sigmas"] <= DEPTH_SIGMAS
    else:
        out["depth_error_m"] = float(det["depth_m"] - target[2])
        out["depth_error_sigmas"] = abs(out["depth_error_m"]) / sigma
        within = out["depth_error_sigmas"] <= DEPTH_SIGMAS
    # The multipath term is what must not run away (the rest of the sigma is the angle's own: noise, roll, and how long
    # ago the attitude was known, which a scenario without an attitude history makes large by itself).
    out["multipath_limit_m"] = float(max(det["depth_m"], water_depth - det["depth_m"])) if water_depth else 3.0 + 0.003 * rng
    tight = (out["multipath_sigma_m"] or 0.0) <= out["multipath_limit_m"]
    out["sigma_says_something"] = bool(tight)
    out["honest"] = bool(within and tight)
    return out


def self_test(spec: dict, out: Path, kinds=KINDS, engines=("python", "cpp"), log=print) -> dict:
    """Run the build's simulated trials through the chain and check them against their truth."""
    from gpusonar import core
    from gpusonar.sim import run_scenario
    out = Path(out)
    config.add_config_dir(out / "configs")
    results = {"build": spec["build"], "engines": list(engines), "tests": {}}
    rows = int(spec["array"]["rows"])
    sign = 1.0 if spec["array"].get("look", "starboard") == "starboard" else -1.0
    scenarios = bs.scenario_configs(spec)
    try:
        for kind in kinds:
            t0 = time.time()
            res: dict = {"criterion": CRITERIA[kind]}
            try:
                if kind == "stream":
                    res.update(_stream_test(spec))
                elif kind == "passive":
                    sc = scenarios["passive"]
                    truth = sc.pop("truth")
                    rec = run_scenario(sc).records[-1]
                    f_lo, f_hi = (float(x) for x in spec["projector"]["band_hz"])
                    own = np.asarray(sc["platform"]["position"], dtype=float)
                    want = sorted(float(np.degrees(np.arctan2(s[0] - own[0], sign * (s[1] - own[1])))) for s in truth["sources"])
                    res["true_bearings_deg"] = want
                    ok = True
                    for label, kernels in (("eigen", False), ("kernels", True)):
                        try:
                            # With stacked rows the elevation option must be on: the rows are then handled as rows (as `elevation=1` in listen.options).
                            frames, _ = core.doa_passive(rec, f_lo, f_hi, n_fft=256, hop=128, n_average=12, first_deg=-60.0, last_deg=60.0, max_sources=2, min_snr_db=3.0, kernels=kernels,
                                                         **({"elevation": True, "elevation_step_deg": 0.25} if rows > 1 else {}))
                        except ValueError as exc:
                            if kernels and "at most 64" in str(exc):
                                res[label] = {"skipped": f"{rec.samples.n_channels} channels: {exc} (the Eigen path has no limit)"}
                                continue
                            raise
                        good, worst = 0, 0.0
                        for f in frames:
                            got = sorted(float(np.degrees(p[0])) for p in f["peaks"])
                            if len(got) == 2 and all(abs(a - b) <= 1.0 for a, b in zip(got, want)):
                                good += 1
                                worst = max(worst, max(abs(a - b) for a, b in zip(got, want)))
                        res[label] = {"frames": len(frames), "frames_with_both_within_1_deg": good, "worst_error_deg": worst}
                        ok = ok and len(frames) > 0 and good >= 0.8 * len(frames)
                    res["ok"] = bool(ok)
                elif kind == "submerged" and kind not in scenarios:
                    res["skipped"] = "the spec names no target class deeper than 10 m (targets:)"
                    res["ok"] = True
                elif kind == "submerged":
                    sc = scenarios[kind]
                    truth = sc.pop("truth")
                    records = run_scenario(sc).records
                    chain = bs.chain_config(spec, sync=False)                            # as deployed: no profile; and here no water depth either
                    chain.pop("engine", None)
                    chain["tracker"] = dict(chain.get("tracker") or {}, confirm_hits=2)
                    if chain.get("elevation"):
                        chain["elevation"] = dict(
                            chain["elevation"],
                            ssp=None,
                            profile=None,
                            gradient_per_s=float(bs.get(spec, "sound_speed", "gradient_per_s", 0.017)),
                            water_depth=None,
                        )
                        chain["elevation"].pop("sector_from_depth", None)
                    ok = True
                    for engine in engines:
                        reports = _run(records, chain, engine)
                        last = reports[-1]
                        movers = [t for t in last["tracks"] if t["kind"] == "mover"]
                        e = {"tracks": sorted(t["kind"] for t in last["tracks"]), "mover_speed_m_s": [t["speed_m_s"] for t in movers],
                             "mover_heading_deg": [float(np.degrees(np.arctan2(t.get("vy", 0.0), t["vx"]))) for t in movers],
                             "depth_m": [t.get("depth_m") for t in movers], "depth_sigma_m": [t.get("depth_sigma_m") for t in movers],
                             "depth_profile_source": [t.get("depth_profile_source") for t in movers],
                             "detections_with_several_possible_elevations": sum(1 for r in reports for dd in r["detections"] if dd.get("elevation_alternatives_deg")),
                             "first_ping_with_a_track": next((i + 1 for i, r in enumerate(reports) if r["tracks"]), None)}
                        good = [t for t in movers if abs(t["speed_m_s"] - truth["speed_m_s"]) <= 1.0
                                and abs(np.degrees(np.angle(np.exp(1j * (np.arctan2(t.get("vy", 0.0), t["vx"]) - np.radians(truth["heading_deg"])))))) <= 15.0]
                        honest = all(t.get("depth_m") is None or not t.get("depth_sigma_m") or abs(t["depth_m"] - truth["depth_m"]) <= 2.0 * t["depth_sigma_m"] for t in good)
                        e["true_depth_within_two_sigma"] = bool(honest)
                        e["ok"] = bool(good) and honest
                        res[engine] = e
                        ok = ok and e["ok"]
                    res["ok"] = bool(ok)
                else:
                    sc = scenarios[kind]
                    truth = sc.pop("truth")
                    records = run_scenario(sc).records
                    chain = bs.chain_config(spec, sync=bool(truth.get("sync")))
                    chain.pop("engine", None)
                    chain["tracker"] = dict(chain.get("tracker") or {}, confirm_hits=2)
                    if chain.get("elevation"):
                        chain["elevation"] = dict(
                            chain["elevation"],
                            ssp=None,
                            profile=None,
                            gradient_per_s=None,
                            gradient_sigma_per_s=0.0,
                            water_depth=truth.get("water_depth"),
                        )   # the simulated water is isovelocity
                        if truth.get("water_depth") is None:
                            chain["elevation"].pop("sector_from_depth", None)
                    ok = True
                    for engine in engines:
                        reports = _run(records, chain, engine)
                        last = reports[-1]
                        e: dict = {"detections": len(last["detections"]), "seconds_per_ping": float(np.median([r["processing_seconds"] for r in reports]))}
                        if kind == "passing":
                            movers = [t for t in last["tracks"] if t["kind"] == "mover"]
                            e["tracks"] = sorted(t["kind"] for t in last["tracks"])
                            e["mover_speed_m_s"] = [t["speed_m_s"] for t in movers]
                            e["ok"] = bool(movers) and any(abs(t["speed_m_s"] - truth["speed_m_s"]) <= 1.0 for t in movers)
                        else:
                            bounded = kind in ("shallow", "rehearsal")
                            # With boundaries a detection is a cluster of the direct echo and its first bounces, a few metres deep. Range and bearing
                            # are checked here and, in free field, the depth against the truth to 3 m + 0.3 % of the range.
                            e["targets"] = [_check_target(last, t, rows if truth.get("check_depth") and not bounded else 1, 0.0, sign, range_tolerance=6.0 if bounded else 3.0,
                                                          first_arrival=bounded, bias_per_m_s=_hfm_bias_per_m_s(spec),
                                                          own_velocity=sc["platform"].get("velocity"))
                                            for t in truth["targets"]]
                            e["ok"] = all(t["ok"] for t in e["targets"])
                            if truth.get("check_depth") and rows > 1:
                                # Every ping, not the last alone: the truth within two of the depth's own stated sigma, and that sigma saying something.
                                # (Where direct, surface and bottom echoes share the range cell the rows read a boundary: the depth cannot be right, and
                                # what is checked is that the chain says so. A fixed allowance in degrees was here before; it passed or failed by luck.)
                                e["depth_pings"] = [[_check_depth(r, t, truth.get("water_depth"), sign) for r in reports] for t in truth["targets"]]
                                seen = [[c for c in per if c is not None] for per in e["depth_pings"]]
                                e["depth_honest"] = all(per and all(c["honest"] for c in per) for per in seen)
                                e["ok"] = e["ok"] and e["depth_honest"]
                            if truth.get("sync"):
                                e["sync_ok"], e["sync_worst_residual_us"] = bool(last["sync"]["ok"]), float(last["sync"]["worst_residual_us"])
                                e["ok"] = e["ok"] and e["sync_ok"] and e["sync_worst_residual_us"] < 1.0
                        res[engine] = e
                        ok = ok and e["ok"]
                    res["ok"] = bool(ok)
            except Exception as exc:  # noqa: BLE001  a self-test reports what broke and goes on to the next
                res["ok"], res["error"] = False, f"{type(exc).__name__}: {exc}"
            res["seconds"] = round(time.time() - t0, 1)
            results["tests"][kind] = res
            log(f"  {spec['build']:24s} {kind:10s} {'pass' if res['ok'] else 'FAIL'}  ({res['seconds']} s)" + (f"  {res['error']}" if res.get("error") else ""))
    finally:
        config.remove_config_dir(out / "configs")
    results["ok"] = all(r["ok"] for r in results["tests"].values())
    (out / "self_test.json").write_text(json.dumps(results, indent=2, default=float) + "\n")
    return results


def _stream_test(spec: dict) -> dict:
    """Two short pings at the boards' rate as board blocks: both assemblers, and UDP loopback."""
    from gpusonar import core
    from gpusonar.sim import Scene, make_pose, simulate_ping
    from gpusonar.sonar import SonarModel
    from gpusonar.sources import FlankBoardEmulator, PingAssembler, make_source
    n = bs.names(spec)
    r0 = float(bs.window_range(spec)[0]) + 100.0
    over = {"receive": {"window": {"range": [r0, r0 + 60.0]}}}
    sonar = SonarModel.load(n["sonar"], over)
    rng = np.random.default_rng(3)
    # Pings 3 s apart, or (a pulse long enough that the window, which closes 2 r / c + T after the trigger, runs past 2.5 s: the
    # 2 s hyperbolic sweep of D-256 closes it at 4.2 s) the next whole second after the window closes, plus one.
    t_close = 2.0 * (r0 + 60.0) / 1500.0 + float(spec["projector"]["waveform"]["duration_s"])
    interval = 3.0 if t_close < 2.5 else float(np.ceil(t_close)) + 1.0
    recs = [simulate_ping(sonar, make_pose(position=(0.0, 0.0, 10.0)), Scene().add_points([[20.0, r0 + 30.0, 12.0]], target_strength_db=10.0), environment={"sound_speed": 1500.0},
                          sequence=i, time_ns=int(interval * 1e9 * i), noise_rms=1e-5, rng=rng, adc=False) for i in range(2)]
    n_ch = recs[0].samples.n_channels
    lsb = recs[0].metadata.adc_full_scale / 2 ** 23

    def same(got):
        # half a count, plus what single precision cannot hold at the record's largest sample (the earlier fixed 0.001 count
        # was less than that once levels rose 3 dB: D-102)
        slack = 0.501 * lsb + 2.0 * float(np.spacing(np.float32(max(np.abs(w.samples.array).max() for w in recs))))
        return bool(len(got) == len(recs) and all(g.samples.array.shape == w.samples.array.shape and np.abs(g.samples.array - w.samples.array).max() <= slack for g, w in zip(got, recs)))

    from gpusonar.sources.flank_stream import block_samples_for
    block = block_samples_for(n_ch)                             # the stream's payload budget, whatever the channel count
    emulator = FlankBoardEmulator(recs, interval, block_samples=block)
    blocks = list(emulator.blocks())
    out = {"channels": n_ch, "boards": len(sonar.boards), "block_samples": block, "block_bytes": len(blocks[0])}
    assembler = PingAssembler(sonar)
    out["python_assembler_ok"] = same([r for b in blocks for r in assembler.feed(b)])
    cpp = core.PingAssemblerCpp(sonar.make_record(make_pose()))
    out["cpp_assembler_ok"] = same([r for b in blocks for r in cpp.feed(b)])
    source = make_source({"type": "flank_udp", "sonar": n["sonar"], "sonar_overrides": over, "host": "127.0.0.1", "port": 0, "max_pings": len(recs), "timeout": 20.0})
    try:
        sender = emulator.send(source.port, pace=0.0)
        got = list(source)
        sender.join(timeout=60.0)
        out["udp_loopback_ok"] = same(got)
        out["udp_lost_samples"] = int(source.assembler.lost_samples)
    finally:
        source.close()
    out["ok"] = bool(out["python_assembler_ok"] and out["cpp_assembler_ok"] and out["udp_loopback_ok"] and out["udp_lost_samples"] == 0)
    return out


def field_table() -> str:
    """The spec's fields as a Markdown table (docs/REFERENCE_DESIGN.md holds it; a test keeps the two together)."""
    L = ["| Field | Unit | Needed | Meaning | Where a spec sheet has it | If unknown |", "| --- | --- | --- | --- | --- | --- |"]
    for section, fields in bs.SCHEMA.items():
        for name, (kind, unit, required, meaning, where, unknown) in fields.items():
            if isinstance(kind, tuple):
                meaning = f"{meaning} (one of: {', '.join(kind)})"
            L.append(f"| `{section}.{name}` | {unit or '—'} | {'yes' if required else 'no'} | {meaning} | {where or '—'} | {unknown} |")
    return "\n".join(L)


def planning_table() -> str:
    """The fields of a target class and of an environment (`targets:`, `environments:` of a spec) as a Markdown table."""
    from gpusonar import depthplan, target_classes
    L = ["| Field | Unit | Needed | Meaning | Where to find it | If unknown |", "| --- | --- | --- | --- | --- | --- |"]
    for section, fields in (("targets[]", target_classes.FIELDS), ("environments[]", depthplan.ENVIRONMENT_FIELDS)):
        for name, (kind, unit, required, meaning, where, unknown) in fields.items():
            if isinstance(kind, tuple):
                meaning = f"{meaning} (one of: {', '.join(kind)})"
            L.append(f"| `{section}.{name}` | {unit or '—'} | {'yes' if required else 'no'} | {meaning} | {where or '—'} | {unknown} |")
    return "\n".join(L)


def write_fields_doc(path: Path | None = None) -> Path:
    """Update the generated field and planning tables in `docs/REFERENCE_DESIGN.md`."""
    import re
    doc = path or (ROOT / "docs" / "REFERENCE_DESIGN.md")
    text = doc.read_text()
    for head, repl in (
        (r"\| Field \| Unit \| Needed \| Meaning \| Where to find it \| If unknown \|", planning_table()),
        (r"\| Field \| Unit \| Needed \| Meaning \| Where a spec sheet has it \| If unknown \|", field_table()),
    ):
        text, n = re.subn(head + r"(?:\n\|.*\|)+", repl, text, count=1)
        if n != 1:
            raise RuntimeError(f"table header {head!r} not found in {doc}")
    doc.write_text(text)
    return doc


# --- the shipped builds -------------------------------------------------------------------------------

def shipped_files() -> dict:
    """{path under configs/: text} of the sonar and deployment files of every shipped build."""
    out = {}
    for name in bs.shipped():
        spec = bs.load(name)
        if spec.get("shipped_configs") is False:
            continue
        bs.check(spec)
        for rel, text in bs.files(spec).items():
            if not rel.startswith("scenarios/"):
                out[rel] = text
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--template", action="store_true", help="also write template.h5 (one empty record of the full receive window)")
    ap.add_argument("--no-diagrams", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--only", help="self-tests to run, comma separated: " + ", ".join(KINDS))
    ap.add_argument("--engines", default="python,cpp")
    ap.add_argument("--fields", action="store_true", help="print the table of the spec's fields")
    ap.add_argument("--write-fields", action="store_true", help="update the field tables in docs/REFERENCE_DESIGN.md")
    ap.add_argument("--write-shipped", action="store_true")
    ap.add_argument("--check-shipped", action="store_true")
    args = ap.parse_args(argv)
    if args.fields:
        print(field_table() + "\n\n" + planning_table())
        return 0
    if args.write_fields:
        p = write_fields_doc()
        print("wrote", p.relative_to(ROOT))
        return 0
    if args.write_shipped or args.check_shipped:
        bad = []
        for rel, text in shipped_files().items():
            p = ROOT / "configs" / rel
            if args.write_shipped:
                p.write_text(text)
                print("wrote", p.relative_to(ROOT))
            elif not p.exists() or p.read_text() != text:
                bad.append(rel)
        if bad:
            print("not what the specs generate (run tools/build_from_spec.py --write-shipped):", ", ".join(bad))
            return 1
        return 0
    if not args.spec:
        ap.error("give a spec (a name under configs/builds or a path)")
    spec = bs.load(args.spec)
    issues = bs.validate(spec)
    for i in issues:
        print(i)
    if any(i.level == "error" for i in issues):
        return 1
    if args.validate:
        print(f"{spec['build']}: valid ({len(issues)} warning{'s' if len(issues) != 1 else ''})")
        return 0
    if not args.out:
        ap.error("give --out DIR (or --validate)")
    written = generate(spec, Path(args.out), template=args.template, diagrams=not args.no_diagrams)
    print(f"{spec['build']}: {len(written)} files under {args.out}")
    if args.self_test:
        kinds = tuple(k for k in (args.only.split(",") if args.only else KINDS))
        res = self_test(spec, Path(args.out), kinds=kinds, engines=tuple(args.engines.split(",")))
        print(f"{spec['build']}: self-tests {'PASS' if res['ok'] else 'FAIL'} ({args.out}/self_test.json)")
        return 0 if res["ok"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
