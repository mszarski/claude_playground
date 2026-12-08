#!/usr/bin/env python3
"""Run the real-time tick-driven simulation host (`gpusonar.sim.realtime_host.RealtimeSimHost`, RTSIM-2..4,
sonar-eau0) behind a tick bus: an external world engine sends ownship and asset ticks, the host transmits, synthesises
each ping once its receive window is complete, runs the LiveChain when a chain is given, and publishes
`gpusonar.sim_event.v1` events (`gpusonar.sim.transport`).

    tools/sonar_sim_host.py --sonar flank_32 [--sonar-overrides JSON] [--environment JSON] [--chain chain.json]
        [--ping-interval 2.0] [--stream-mode ping_complete|gsfb_frames|passive_chunks]
        [--transport stdio | --transport udp --listen 127.0.0.1:47001 --publish 127.0.0.1:47002 [--frames HOST:PORT]]
        [--origin-lla LAT,LON[,ALT]] [--seed 0] [--backend auto|host|cuda|metal] [--max-ticks N] [--idle-timeout S]

The default transport is stdio (JSON lines in on stdin, events out on stdout): no socket is opened unless
`--transport udp` (bound to the address given, 127.0.0.1 by default) or `--transport zmq` (needs pyzmq) is chosen.
Ticks and commands are the mappings of `gpusonar/sim/transport.py`'s docstring; assets are registered with
{"cmd": "upsert_asset", "spec": {...}} before their first tick. The host keeps one NED frame per session; with
`--origin-lla`, ticks may give `lla` positions and events carry `ownship_lla` and each track's `world_lla`.
Nothing here changes a scenario or a shipped result.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))


def _json_arg(text: str | None):
    if text is None:
        return None
    p = pathlib.Path(text)
    if p.suffix in (".json", ".yaml", ".yml") and p.exists():
        if p.suffix == ".json":
            return json.loads(p.read_text())
        from gpusonar.config import load_yaml          # reads 38.0e3 as a number (tests/python/test_yaml_numbers.py)
        return load_yaml(p)
    return json.loads(text)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sonar", required=True, help="sonar name (configs/sonars) or path")
    ap.add_argument("--sonar-overrides", help="JSON mapping (or a .json/.yaml file) merged over the sonar")
    ap.add_argument("--environment", help='JSON environment mapping, e.g. \'{"sound_speed": 1500.0}\'')
    ap.add_argument("--chain", help="LiveChain configuration (JSON text or a .json/.yaml file); none: no processing")
    ap.add_argument("--ping-interval", type=float, default=None, help="automatic transmit period, s (none: trigger_ping only)")
    ap.add_argument("--stream-mode", default="ping_complete", choices=("ping_complete", "gsfb_frames", "passive_chunks"))
    ap.add_argument("--chunk-duration", type=float, default=0.5, help="passive chunk length, s")
    ap.add_argument("--noise-rms", type=float, default=0.0)
    ap.add_argument("--transport", default="stdio", choices=("stdio", "udp", "zmq"))
    ap.add_argument("--listen", default="127.0.0.1:0", help="udp: HOST:PORT to receive ticks on (default any free port on loopback)")
    ap.add_argument("--publish", default=None, help="udp: HOST:PORT to send events to")
    ap.add_argument("--frames", default=None, help="udp: HOST:PORT to send GSFB blocks to (gsfb_frames mode)")
    ap.add_argument("--zmq-sub", default=None, help="zmq: endpoint to subscribe to for ticks")
    ap.add_argument("--zmq-pub", default=None, help="zmq: endpoint to publish events on")
    ap.add_argument("--origin-lla", default=None, help="LAT,LON[,ALT] of the NED frame origin")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", default="auto", help="auto | host | cuda | metal")
    ap.add_argument("--max-ticks", type=int, default=None)
    ap.add_argument("--idle-timeout", type=float, default=None, help="stop after this many seconds without a message")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    from gpusonar.sim import transport as tp
    from gpusonar.sim.realtime_host import RealtimeSimHost

    env = _json_arg(args.environment) or {}
    frame = None
    if args.origin_lla:
        origin = [float(v) for v in args.origin_lla.split(",")]
        frame = tp.GeoFrame(origin)
        env.setdefault("frame_origin_lla", list(frame.origin_lla))
    sonar = {"name": args.sonar, "overrides": _json_arg(args.sonar_overrides)}
    host = RealtimeSimHost(sonar, env, backend=args.backend, seed=args.seed, chain=_json_arg(args.chain),
                           ping_interval_s=args.ping_interval, stream_mode=args.stream_mode,
                           chunk_duration_s=args.chunk_duration, noise_rms=args.noise_rms)
    if args.transport == "udp":
        transport = tp.UdpJsonTransport(listen=args.listen, publish_to=args.publish, frames_to=args.frames)
        print(json.dumps({"listening": list(transport.address)}), file=sys.stderr, flush=True)
    elif args.transport == "zmq":
        if not (args.zmq_sub and args.zmq_pub):
            raise SystemExit("--transport zmq needs --zmq-sub and --zmq-pub")
        transport = tp.ZmqTransport(args.zmq_sub, args.zmq_pub)
    else:
        transport = tp.StdioJsonTransport()
    try:
        stats = tp.serve(host, transport, frame=frame, idle_timeout_s=args.idle_timeout, max_ticks=args.max_ticks)
    finally:
        transport.close()
        host.close()
    stats["host"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in host.stats.items()}
    print(json.dumps({"stopped": stats}), file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
