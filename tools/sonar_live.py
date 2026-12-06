#!/usr/bin/env python3
"""Run the long-range array chain on a live stream, a recording or a simulation.

    tools/sonar_live.py configs/deploy/popoto_vehicle.yaml             # the boards, over UDP
    tools/sonar_live.py CONFIG --replay flight.h5                      # a recording, same chain
    tools/sonar_live.py CONFIG --scenario popoto_12km                  # the simulator, same chain
    tools/sonar_live.py CONFIG --emulate flank_target_1km --port 0     # simulated pings sent as
                                                                       # board blocks over UDP
    tools/sonar_live.py CONFIG --emulate SCENARIO --per-board          # ... as one stream per capture
                                                                       # board, merged (source.boards)
    tools/sonar_live.py CONFIG --engine cpp ...                        # any of the above through libs/live
    tools/sonar_live.py CONFIG --export-template template.h5           # for the standalone C++ program:
                                                                       # writes the array's template record and
                                                                       # prints the build/bin/sonar_live command

Paths under `output` may hold strftime fields (%Y%m%d_%H%M%S). --out DIR puts every output
in DIR instead. Ends when the source does, or after --pings.
"""
import argparse
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from gpusonar.config import load_yaml  # noqa: E402
from gpusonar.live import LiveChain, NavListener  # noqa: E402
from gpusonar.sources import make_source  # noqa: E402


def export_template(cfg: dict, path: str, program: str = "build/bin/sonar_live") -> str:
    """Write one empty ping record of the configured sonar (array, waveform, receive window, ADC
    scale) — plus a second record for `short_range` when `short_range.enabled: true` — and return
    the command that runs the same deployment file through build/bin/sonar_live."""
    import shlex

    from gpusonar import core
    from gpusonar.live import program_options
    from gpusonar.sonar import SonarModel, short_range_block, short_range_config
    src = cfg["source"]
    sonar = SonarModel.load(src["sonar"], src.get("sonar_overrides"))
    from gpusonar.sources.flank_stream import window_sound_speed
    c = window_sound_speed(src.get("sound_speed"))             # the receive window's layout, as flank_udp takes it
    env = {"sound_speed": c} if c else None
    writer = core.RecordWriter(path)
    template = sonar.make_record(core.Pose(), environment=env)
    writer.write(template)
    if short_range_block(sonar.config) is not None:
        short_sonar = SonarModel.from_config(short_range_config(sonar.config))
        writer.write(short_sonar.make_record(core.Pose(), environment=env))
    writer.close()
    # The one mapping of a deployment file to the program's key=value settings (also chain.options of a build).
    o = program_options(cfg.get("chain") or {}, template, cfg)
    out = cfg.get("output") or {}
    if src.get("port") is None:
        raise ValueError("source.port: the deployment file must name the port the boards send to (no default)")
    cmd = [program, "--udp", str(src["port"]), "--template", path]
    if (cfg.get("nav") or {}).get("port"):
        cmd += ["--nav-port", str(cfg["nav"]["port"])]
    if out.get("recording"):
        cmd += ["--recording", out["recording"]]               # the program fills strftime fields itself
    if out.get("report"):
        cmd += ["--report", out["report"]]
    if out.get("report_udp"):
        cmd += ["--report-udp", f"{out['report_udp'][0]}:{out['report_udp'][1]}"]
    cmd += [f"{k}={v}" for k, v in o.items()]
    passive = cfg.get("passive") or {}
    if passive.get("tonal") is not None:
        # Goertzel lines and DEMON when listening (--listen or --passive): tonal=1 and one tonal_<key> per setting.
        from gpusonar.tonal import cpp_options
        cmd += [f"{k}={v}" for k, v in cpp_options(passive["tonal"], passive.get("f_low", 0.0), passive.get("f_high", 0.0)).items()]
    return " ".join(shlex.quote(c) for c in cmd)


# --per-board: board k's capture starts k x 1031 samples (about 10 ms) before the reference board's, so that the
# merge has counters and capture starts to align (ours; any values within the first window's lead would do).
PER_BOARD_START_STEP = 1031


def emulated_source(src_cfg: dict, scenario, per_board: bool = False) -> tuple:
    """(source, sender thread) of --emulate: the scenario's pings simulated, sent as board blocks over UDP to a
    `flank_udp` source set up as the deployment file's, but for the scenario's sonar and the scenario's sound speed.
    The simulated board lays its receive window out at the speed the simulator made the pings with (the scenario's
    water, D-140), so the receiver must too: at the sonar file's nominal speed the window opens and closes at other
    samples, the synchronisation bursts are not where the chain looks, and ranges are scaled by the ratio of the two
    speeds (sonar-8zj)."""
    from gpusonar.config import load_scenario_config
    from gpusonar.sim import run_scenario
    from gpusonar.sonar import SonarModel, short_range_block
    from gpusonar.sources import FlankBoardEmulator
    sc = load_scenario_config(scenario)
    records = run_scenario(sc).records
    sonar_model = SonarModel.load(sc["sonar"], sc.get("sonar_overrides"))
    mixed_sr = short_range_block(sonar_model.config) is not None and len(records) >= 2
    interval = None if mixed_sr else float(sc["pings"]["interval"])
    src_cfg = dict(src_cfg, sonar=sc["sonar"], sonar_overrides=sc.get("sonar_overrides"), host="127.0.0.1",
                   sound_speed=float(records[0].environment.sound_speed), max_pings=len(records), timeout=10.0)
    if per_board and src_cfg.get("boards") is None:
        src_cfg["boards"] = {}
    source = make_source(src_cfg)
    if source.merger is not None:
        # One stream per board (sonar-6f9): each its own counter, capture start and blocks, merged by the source.
        from gpusonar.sources.board_merge import BoardStreamEmulator
        boards = [{"id": b.id, "first": b.first, "count": b.count} for b in source.merger.boards]
        offsets = [0 if b["id"] == source.merger.reference else -PER_BOARD_START_STEP * (k + 1) for k, b in enumerate(boards)]
        # Capture starts stamped on the simulator's clock (the first transmit at the scenario's time).
        sender = BoardStreamEmulator(records, interval, boards, start_offsets=offsets,
                                     start_ns=int(records[0].transmit.time_ns),
                                     sample_bytes=int(src_cfg.get("sample_bytes", 3))).send(source.port, pace=0.25)
        return source, sender
    sender = FlankBoardEmulator(records, interval,
                                start_ns=int(records[0].transmit.time_ns) if mixed_sr else 0,
                                sample_bytes=int(src_cfg.get("sample_bytes", 3))).send(source.port, pace=0.25)
    return source, sender


def ping_line(r: dict) -> str:
    """One line for the terminal from a ping's report."""
    kinds = {}
    for t in r["tracks"]:
        kinds[t["kind"]] = kinds.get(t["kind"], 0) + 1
    return (f"ping {r['ping']:4d}  detections {len(r['detections']):3d}  tracks {json.dumps(kinds)}  "
            f"{r['processing_seconds'] * 1e3:.0f} ms")


def apply_scenario_profile(cfg: dict, sc: dict) -> None:
    """When chain.imaging_profile.mode is 'scene' without an explicit imaging_profile.ssp (and backprojection
    without sweep_bank), populate chain.imaging_profile.ssp (and water_depth_m when known) from the resolved
    scenario environment's profile so both Python and C++ chains image through the scene's cast."""
    from gpusonar import doppler
    from gpusonar.live import DEFAULTS, _merge
    chain_cfg = dict(cfg.get("chain") or {})
    merged = _merge(DEFAULTS, chain_cfg)
    ip = merged.get("imaging_profile")
    if not isinstance(ip, dict) or ip.get("mode") != "scene" or ip.get("ssp"):
        return
    if merged.get("beamformer") != "backprojection" or doppler.on(merged.get("doppler")):
        return
    env = sc.get("environment") or {}
    prof = env.get("profile")
    if not isinstance(prof, dict):
        return
    depth, speed = prof.get("depth"), prof.get("speed")
    if depth is None or speed is None or len(depth) != len(speed) or len(depth) < 2:
        return
    new_ip = dict(chain_cfg.get("imaging_profile") or {})
    new_ip["ssp"] = {"depth": [float(v) for v in depth], "speed": [float(v) for v in speed]}
    if new_ip.get("water_depth_m") is None:
        wd = env.get("water_depth")
        if wd is not None and float(wd) > 0.0 and float(wd) >= max(new_ip["ssp"]["depth"]):
            new_ip["water_depth_m"] = float(wd)
    chain_cfg["imaging_profile"] = new_ip
    cfg["chain"] = chain_cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", help="deployment configuration file (or pass --config)")
    ap.add_argument("--config", dest="config_opt", help="deployment configuration file")
    ap.add_argument("--replay", help="a container file to process instead of the configured source")
    ap.add_argument("--scenario", help="a simulated scenario to process instead")
    ap.add_argument("--emulate", help="a scenario to simulate and send to the configured UDP source as board blocks")
    ap.add_argument("--per-board", action="store_true",
                    help="with --emulate: send one stream per capture board and merge them (source.boards, {} if absent)")
    ap.add_argument("--port", type=int, help="override the UDP port (0: any free port)")
    ap.add_argument("--out", help="directory for the recording, report and taps")
    ap.add_argument("--pings", type=int)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--engine", choices=["python", "cpp"], help="override chain.engine")
    ap.add_argument("--export-template", metavar="FILE",
                    help="write the configured sonar's template record and print the equivalent build/bin/sonar_live command")
    ap.add_argument("--program", default="build/bin/sonar_live", help="path of the C++ program in the printed command")
    args = ap.parse_args(argv)
    if args.config and args.config_opt and args.config != args.config_opt:
        ap.error("cannot specify two different deployment files via positional config and --config")
    config_path = args.config_opt or args.config
    if not config_path:
        ap.error("the following arguments are required: config")
    cfg = load_yaml(config_path)
    if args.engine:
        cfg["chain"] = dict(cfg.get("chain") or {}, engine=args.engine)
    sc = None
    if args.scenario:
        from gpusonar.config import load_scenario_config
        sc = load_scenario_config(args.scenario)
        apply_scenario_profile(cfg, sc)
    if args.export_template:
        print(export_template(cfg, args.export_template, args.program))
        return 0
    out = dict(cfg.get("output") or {})
    stamp = time.strftime
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        out = {"recording": f"{args.out}/recording.h5", "report": f"{args.out}/report.jsonl",
               "report_udp": out.get("report_udp"), "taps": dict(out.get("taps") or {"pings": 1}, dir=f"{args.out}/taps")}
    sender = None
    if args.scenario:
        from gpusonar.sim import run_scenario
        source = run_scenario(sc).records
    elif args.replay:
        source = make_source({"type": "container", "path": args.replay})
    else:
        src_cfg = dict(cfg["source"])
        if args.port is not None:
            src_cfg["port"] = args.port
        if src_cfg.get("decimate") is not None and (cfg.get("chain") or {}).get("sync"):
            from gpusonar.live import sync_reference
            src_cfg["reference"] = sync_reference(cfg["chain"])    # the receiver synchronises the boards as it decimates
        if args.emulate:
            source, sender = emulated_source(src_cfg, args.emulate, per_board=args.per_board)
        else:
            source = make_source(src_cfg)
    nav_cfg = cfg.get("nav") if not (args.scenario or args.replay or args.emulate) else None
    nav = NavListener.from_config(nav_cfg) if nav_cfg else None
    with LiveChain(cfg.get("chain"), nav=nav, recording=stamp(out["recording"]) if out.get("recording") else None,
                   report_path=stamp(out["report"]) if out.get("report") else None,
                   report_udp=out.get("report_udp"), taps=out.get("taps"),
                   **({"report_udp_max_bytes": int(out["report_udp_max_bytes"])} if out.get("report_udp_max_bytes") else {})) as chain:
        for record in source:
            r = chain.process(record)
            if chain.pings == 1:
                # What the first ping resolved of the sizes the configuration leaves to the sonar, and what to look at.
                print(f"chain settings {json.dumps(chain.resolved)}", file=sys.stderr, flush=True)
            if not args.quiet:
                print(ping_line(r), flush=True)
            if args.pings and chain.pings >= args.pings:
                break
    if hasattr(source, "close"):
        source.close()
    counters = {k: getattr(source, k) for k in ("dropped_blocks", "overrun_pings", "bad_blocks") if getattr(source, k, 0)}
    if chain.reports_split:
        counters["reports_split"] = chain.reports_split
    if chain.sbl_fallbacks:
        counters["sbl_fallbacks"] = chain.sbl_fallbacks
    if counters:
        print(f"sonar_live: {json.dumps(counters)}", file=sys.stderr, flush=True)
    boards = source.board_stats() if hasattr(source, "board_stats") else None
    if boards is not None:
        print(f"sonar_live: boards {json.dumps(boards)}", file=sys.stderr, flush=True)
    if sender:
        sender.join(timeout=30.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
