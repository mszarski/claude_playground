#!/usr/bin/env python3
"""A trial recording + vehicle navigation + sound-speed cast -> a container of ping records (CAL-2, sonar-4g8b).

    tools/ingest_trial_log.py --wav capture.wav --sidecar capture.yaml --out /data/run01_work/trial_records.h5
    tools/ingest_trial_log.py --wav capture.wav --sidecar capture.yaml --nav vehicle_nav.csv --nav-map configs/nav/generic_csv.yaml \\
        --ctd cast01.csv --out trial_records.h5 --summary ingest.json
    tools/ingest_trial_log.py --raw-pcm dump.bin --raw-dtype int24_le --raw-channels 9 --sidecar capture.yaml --out records.h5
    tools/ingest_trial_log.py --daq boards_dir/ --sidecar capture.yaml --out records.h5     # one .wav per board, same rate/length
    tools/ingest_trial_log.py --daq run.sio --sidecar capture.yaml --out records.h5          # Scripps .sio

The sidecar is the WAV sidecar of docs/RECORD_FORMAT.md (elements, transmit, pings, pose, environment), plus:
  raw: {dtype: int16_le | int24_le | int32_le | float32_le, n_channels, header_bytes}   a raw dump's layout
  transmit.monitor_channel: N, transmit.ringdown_s: S   a loopback channel of the transmit drive: its pulse becomes
                                                         the records' replica (waveform type Arbitrary)
  recording_start_ns: Unix ns of the first sample, on the navigation log's clock (the mapping's time offset_s)
Navigation: --nav LOG with --nav-map MAPPING (configs/nav/*.yaml), or --nav DATAGRAMS.jsonl alone (written by
tools/nav_adapter.py --out-file): every sample inside each ping's interval goes into navigation.ins / dvl / depth and
the pose at transmit into geometry (non-stop-and-hop). --ctd: a cast CSV (depth_m with speed_m_s, or temperature_c and
salinity_psu: TEOS-10 polynomial by default), anchored to the log's sound speed at the vehicle's depth when the log has
one. --tvr: a YAML {frequency_hz: [...], db: [...]} turning the monitor's voltage into radiated pressure (unconfirmed
per transducer until measured). Not read: .oculus / .aris (beamformed frames: tools/calibrate_sim.py fls --frames),
Simrad EK80 .raw and GSFB captures (no format description here). --out is refused inside the repository.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--wav", help="multichannel .wav")
    src.add_argument("--raw-pcm", help="raw interleaved dump (layout from --raw-* or the sidecar's raw:)")
    src.add_argument("--daq", help="a directory of per-board .wav files, or a .sio file")
    ap.add_argument("--sidecar", required=True)
    ap.add_argument("--raw-dtype", choices=["int16_le", "int24_le", "int32_le", "float32_le"])
    ap.add_argument("--raw-channels", type=int)
    ap.add_argument("--raw-header-bytes", type=int)
    ap.add_argument("--nav", help="vehicle navigation log, or a datagram file from tools/nav_adapter.py --out-file")
    ap.add_argument("--nav-map", help="navadapter mapping of --nav (configs/nav/*.yaml); none: --nav holds our datagrams")
    ap.add_argument("--ctd", help="sound-speed cast CSV")
    ap.add_argument("--ctd-equation", default="teos10_poly", choices=["teos10_poly", "mackenzie"])
    ap.add_argument("--ctd-lat", type=float, default=30.0, help="latitude for pressure from depth (deg; 30 if unknown)")
    ap.add_argument("--ctd-decay-m", type=float, default=75.0, help="how far from the vehicle's depth the local anchor reaches")
    ap.add_argument("--tvr", help="YAML {frequency_hz: [...], db: [...]} for the monitor channel")
    ap.add_argument("--out", required=True, help="the container (.h5) to write, outside the repository")
    ap.add_argument("--summary", help="write a JSON summary here (counts only: no paths, positions or samples)")
    args = ap.parse_args(argv)

    out = Path(args.out).resolve()
    if ROOT in out.parents:
        ap.error(f"--out {args.out} lies inside the repository: recordings and their records stay outside it")
    import numpy as np

    from gpusonar import trial_ingest as ti

    side = ti.load_yaml(args.sidecar)
    if args.wav:
        fs, audio, bits = ti.read_wav(args.wav)
    elif args.raw_pcm:
        raw = dict(side.get("raw") or {})
        for key, val in (("dtype", args.raw_dtype), ("n_channels", args.raw_channels), ("header_bytes", args.raw_header_bytes)):
            if val is not None:
                raw[key] = val
        if "dtype" not in raw or "n_channels" not in raw:
            ap.error("a raw dump needs dtype and n_channels (--raw-dtype/--raw-channels or the sidecar's raw:)")
        fs, audio, bits = ti.read_daq(args.raw_pcm, raw=raw, sample_rate=side.get("sample_rate", side.get("fs")))
    else:
        fs, audio, bits = ti.read_daq(args.daq)
    side.pop("raw", None)
    track = ti.load_nav_track(args.nav, args.nav_map) if args.nav else None
    ctd = None
    if args.ctd:
        local_c = anchor_z = None
        if track is not None and np.any(np.isfinite(track.sound_speed)):
            t0 = int(side.get("recording_start_ns", 0))
            if track.covers(t0):
                k = int(np.argmin(np.abs(track.time_ns - t0)))
                ok = np.isfinite(track.sound_speed)
                k = int(np.nonzero(ok)[0][np.argmin(np.abs(np.nonzero(ok)[0] - k))])
                local_c, anchor_z = float(track.sound_speed[k]), float(track.position[k, 2])
        ctd = ti.ctd_profile(args.ctd, equation=args.ctd_equation, lat_deg=args.ctd_lat, local_sound_speed=local_c,
                             anchor_depth_m=anchor_z, decay_m=args.ctd_decay_m)
    tvr = ti.load_yaml(args.tvr) if args.tvr else None
    records, summary = ti.ingest(audio, fs, side, bits=bits, nav=track, ctd=ctd, tvr=tvr, name=Path(args.sidecar).name)
    if not records:
        print("ingest_trial_log: no complete ping in the recording", file=sys.stderr)
        return 1
    ti.write_records(out, records)
    summary.update(sample_rate_hz=fs, nav=ti.nav_summary(track) if track is not None else None,
                   ctd={"points": len(ctd["depth_m"]), "equation": ctd["equation"], "anchored": ctd["anchored"]} if ctd else None)
    if args.summary:
        Path(args.summary).write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    rows = summary["nav_rows"]
    print(f"ingest_trial_log: {summary['pings']} pings ({summary['dropped_pings']} dropped), {summary['channels']} channels, "
          f"navigation rows per ping {min(rows) if rows else 0}..{max(rows) if rows else 0}, replica {summary['replica']}, "
          f"profile points {summary['profile_points']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
