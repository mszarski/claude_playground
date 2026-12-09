#!/usr/bin/env python3
"""Pre-flight check of a real recording and its sidecar, before anything is fitted to it (CAL-1, sonar-4g8b).

    tools/validate_real_sidecar.py --wav capture.wav --sidecar capture.yaml --json preflight.json
    tools/validate_real_sidecar.py --wav capture.wav --sidecar capture.yaml --nav nav.csv --nav-map configs/nav/generic_csv.yaml
    tools/validate_real_sidecar.py --raw dump.bin --sidecar capture.yaml      # sidecar raw: {dtype, n_channels, header_bytes}
    tools/validate_real_sidecar.py --log records.h5 --json preflight.json     # a container of ping records
    tools/validate_real_sidecar.py --oculus log.oculus --scenario NAME         # (or --aris) beamformed frames: onset check

Checks, each with a code (CODES below; `error` stops a calibration, `warning` asks a person to look):
  1. header and schema: sidecar sample rate against the audio, one element per channel (the transmit monitor
     channel excluded), unit boresight, numbers that YAML read as text (`38.0e3`), and an explicit `levels_mode`
     (`absolute` only when source_level_db_rms, sensitivity_db, gain_db and scale are finite numbers and none is
     listed under `unconfirmed`);
  2. ADC: fraction of samples on the rail inside each ping window, the overload recovery time after transmit
     (against the sidecar's `blanking_after_s` when given), DC offset, 50/60 Hz mains lines, dead / hot channels;
  3. geometry: surface + bottom bounce ranges from the data (simcal.estimate_hydrophone_multipath_geometry) against
     the stated water depth, |H_acoustic - H_stated| > max(2 m, 8 %) failing; FLS frames: simcal.check_fls_bottom_onset;
  4. channel order and sound speed: diffuse-noise coherence of every channel pair outside the ping windows against
     sinc(2 f d_ij / c) (simcal.audit_channel_order): a swapped or reversed cable, and the sound speed the array's
     baselines imply (|c_coh - c_stated| > 15 m/s warns);
  5. navigation (with --nav and --nav-map): the log covers every transmit, its rate and gaps.

Thresholds are ours (docs/tasks/REMOTE_BOX_CALIBRATION_SUITE.md Step 1.2). The report holds no file paths and no
samples. Exit status: 1 when any error was found, 0 otherwise.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

CODES = {
    "sidecar_unreadable": ("error", "the sidecar or recording cannot be read"),
    "sample_rate_mismatch": ("error", "sidecar sample rate disagrees with the audio"),
    "channel_count_mismatch": ("error", "number of elements disagrees with the number of channels"),
    "boresight_not_unit": ("error", "boresight is not a unit vector (within 1e-4)"),
    "number_as_string": ("error", "a value YAML read as text looks like a number (write 38.0e+3)"),
    "levels_mode_missing": ("error", "the sidecar does not say levels_mode: absolute | relative"),
    "levels_absolute_unconfirmed": ("error", "levels_mode absolute with a missing or unconfirmed gain figure"),
    "record_invalid": ("error", "a ping record fails the record validator"),
    "adc_clipping": ("error", "too many samples on the ADC rail inside the ping windows"),
    "overload_recovery_exceeds_blanking": ("warning", "the receiver is still on the rail after blanking_after_s"),
    "dc_offset": ("warning", "a channel's DC offset exceeds 1 % of full scale"),
    "mains_hum": ("warning", "a 50/60 Hz mains line stands out of the spectrum"),
    "dead_channel": ("error", "a channel's RMS is far below the array median"),
    "hot_channel": ("error", "a channel's RMS is far above the array median"),
    "water_depth_mismatch": ("error", "surface + bottom bounce ranges disagree with the stated water depth"),
    "water_depth_unchecked": ("warning", "no bottom bounce found to check the stated water depth"),
    "fls_bottom_onset_mismatch": ("error", "the first bottom return disagrees with the scenario's altitude and tilt"),
    "channel_permutation": ("error", "noise coherence says channels are wired to other elements than stated"),
    "sound_speed_mismatch": ("warning", "the sound speed the array baselines imply differs from the stated one"),
    "coherence_unchecked": ("warning", "no noise-only stretch long enough for the channel-order audit"),
    "nav_not_covering_pings": ("error", "the navigation log does not cover every transmit time"),
    "nav_rate_low": ("warning", "the navigation log is slower than 10 Hz"),
    "nav_gap": ("warning", "the navigation log has a gap of more than five sample intervals"),
}
LEVEL_KEYS = ("source_level_db_rms", "sensitivity_db", "gain_db", "scale")


class Report:
    def __init__(self):
        self.diagnostics = []
        self.measurements = {}

    def add(self, code, message):
        self.diagnostics.append({"code": code, "severity": CODES[code][0], "message": message})

    def codes(self, severity=None):
        return sorted({d["code"] for d in self.diagnostics if severity is None or d["severity"] == severity})

    def as_dict(self):
        return {"ok": not self.codes("error"), "errors": self.codes("error"), "warnings": self.codes("warning"),
                "diagnostics": self.diagnostics, "measurements": self.measurements}


def _looks_numeric_text(v):
    if not isinstance(v, str):
        return False
    try:
        float(v.replace("_", ""))
    except ValueError:
        return False
    return any(ch.isdigit() for ch in v)


def _walk_strings(obj, where=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk_strings(v, f"{where}.{k}" if where else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk_strings(v, f"{where}[{i}]")
    elif _looks_numeric_text(obj):
        yield where, obj


def _finite_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def check_schema(cfg, rep, n_channels=None, sample_rate=None):
    import numpy as np
    for where, v in _walk_strings(cfg):
        if where in ("file", "array_id", "mode", "levels_mode") or where.startswith(("files", "unconfirmed")):
            continue
        rep.add("number_as_string", f"{where} = {v!r} was read as text")
    fs_side = cfg.get("sample_rate", cfg.get("fs"))
    if sample_rate is not None and fs_side is not None and _finite_number(fs_side) and float(fs_side) != float(sample_rate):
        rep.add("sample_rate_mismatch", f"sidecar says {float(fs_side):g} Hz, the audio {float(sample_rate):g} Hz")
    elements = cfg.get("elements", cfg.get("rx_positions"))
    if n_channels is not None and elements is not None:
        try:
            if isinstance(elements, dict):
                n_el = int(elements.get("count", n_channels))
            else:
                n_el = int(np.asarray(elements, dtype=float).reshape(-1, 3).shape[0])
        except (TypeError, ValueError):
            n_el = -1
        if n_el != n_channels:
            rep.add("channel_count_mismatch", f"{n_el} elements for {n_channels} element channels (monitor channel excluded)")
    for key, vec in (("boresight", cfg.get("boresight")), ("transmit.boresight", (cfg.get("transmit") or {}).get("boresight"))):
        if vec is None:
            continue
        try:
            norm = float(np.linalg.norm(np.asarray(vec, dtype=float)))
        except (TypeError, ValueError):
            norm = float("nan")
        if not abs(norm - 1.0) <= 1e-4:
            rep.add("boresight_not_unit", f"{key} has norm {norm:.6g}")
    mode = cfg.get("levels_mode")
    unconfirmed = set(str(u) for u in (cfg.get("unconfirmed") or []))
    if mode not in ("absolute", "relative"):
        rep.add("levels_mode_missing", f"levels_mode is {mode!r}; say absolute or relative (relative unless every gain is known)")
    elif mode == "absolute":
        wf = ((cfg.get("transmit") or {}).get("waveform") or {})
        values = {"source_level_db_rms": wf.get("source_level_db_rms", cfg.get("source_level_db_rms")),
                  "sensitivity_db": cfg.get("sensitivity_db", cfg.get("sensitivity_db_re_1v_upa")),
                  "gain_db": cfg.get("gain_db", cfg.get("hardware_gain_db")), "scale": cfg.get("scale")}
        bad = [k for k in LEVEL_KEYS if not _finite_number(values[k]) or k in unconfirmed
               or any(u.endswith(k) for u in unconfirmed)]
        if bad:
            rep.add("levels_absolute_unconfirmed", f"levels_mode absolute but {', '.join(bad)} missing or unconfirmed: "
                                                   "use --levels relative --anchor noise")
    rep.measurements["levels_mode"] = mode


def noise_segments(audio, fs, times, win_start, win_len, pulse_s, guard_s=0.005):
    """Stretches outside every ping's window and transmit pulse (the passive gaps between pings)."""
    import numpy as np
    n = audio.shape[1]
    busy = np.zeros(n, dtype=bool)
    for t in times:
        a = int(math.floor((t + min(0.0, win_start) - guard_s) * fs))
        b = int(math.ceil((t + max(win_start + win_len, pulse_s) + guard_s) * fs))
        busy[max(0, a):min(n, b)] = True
    segs, i = [], 0
    while i < n:
        if busy[i]:
            i += 1
            continue
        j = i
        while j < n and not busy[j]:
            j += 1
        segs.append(audio[:, i:j])
        i = j
    return segs


def check_audio(cfg, audio, fs, rep, args):
    import numpy as np
    from gpusonar import simcal, trial_ingest
    full_scale = float(cfg.get("scale", 1.0))
    duration = audio.shape[1] / fs
    times = trial_ingest.ping_times(cfg.get("pings"), duration)
    win_start, win_len = trial_ingest.ping_window(cfg.get("pings"), times, duration)
    window_s = float(args.adc_window) if args.adc_window else win_start + win_len
    health = simcal.adc_health(audio, fs, times, window_s, full_scale=1.0)
    rep.measurements["adc"] = {k: health[k] for k in ("clip_fraction_in_windows", "clip_fraction_file", "recovery_s_max",
                                                     "dc_offset_fraction", "rms_db_below_median", "dead_channels", "hot_channels")}
    if health["clip_fraction_in_windows"] > args.max_clip_fraction:
        rep.add("adc_clipping", f"{100 * health['clip_fraction_in_windows']:.2f} % of samples on the rail in the ping windows "
                                f"(limit {100 * args.max_clip_fraction:.2f} %), channels {health['clipped_channels']}")
    blank = cfg.get("blanking_after_s", (cfg.get("pings") or {}).get("blanking_after_s"))
    if _finite_number(blank) and health["recovery_s_max"] > float(blank):
        rep.add("overload_recovery_exceeds_blanking", f"on the rail until {1e3 * health['recovery_s_max']:.2f} ms after "
                                                      f"transmit, blanking_after_s {1e3 * float(blank):.2f} ms")
    for k, v in enumerate(health["dc_offset_fraction"]):
        if abs(v) > simcal.PREFLIGHT_DC_FRACTION:
            rep.add("dc_offset", f"channel {k}: DC {100 * v:+.2f} % of full scale")
    hum = simcal.mains_hum_lines(audio, fs)
    rep.measurements["mains_lines"] = hum
    for h in hum:
        rep.add("mains_hum", f"{h['frequency_hz']:g} Hz line {h['excess_db']:.1f} dB above its neighbours")
    for k in health["dead_channels"]:
        rep.add("dead_channel", f"channel {k}: {health['rms_db_below_median'][k]:.1f} dB below the array median RMS")
    for k in health["hot_channels"]:
        rep.add("hot_channel", f"channel {k}: {-health['rms_db_below_median'][k]:.1f} dB above the array median RMS")
    bad = set(health["dead_channels"]) | set(health["hot_channels"])

    # channel order and sound speed from the noise between pings
    from gpusonar.sources.wav import _element_table
    try:
        positions = _element_table(cfg.get("elements", cfg.get("rx_positions")), audio.shape[0])
    except Exception:  # noqa: BLE001 (reported by the schema check already)
        positions = None
    c_stated = float((cfg.get("environment") or {}).get("sound_speed", cfg.get("sound_speed", 1500.0)))
    pulse = float((((cfg.get("transmit") or {}).get("waveform") or {}).get("duration", 0.0)))
    segs = noise_segments(audio, fs, times, win_start, win_len, pulse + float((cfg.get("transmit") or {}).get("ringdown_s", 0.0)))
    if positions is not None and audio.shape[0] >= 2:
        d = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
        d_min, d_max = float(d[d > 0].min()), float(d.max())
        f0_low = c_stated / (2.0 * d_max)
        nfft = int(min(8192, max(128, 2 ** math.ceil(math.log2(fs / (f0_low / 8.0))))))
        f_hi = min(0.45 * fs, 2.5 * c_stated / (2.0 * d_min))
        try:
            f, gamma, blocks = simcal.noise_coherence_matrix(segs, fs, nfft=nfft, f_band=(2.0 * fs / nfft, f_hi))
        except ValueError:
            rep.add("coherence_unchecked", f"no noise-only stretch of {nfft} samples between the ping windows")
        else:
            audit = simcal.audit_channel_order(f, gamma, positions, c_stated, exclude=sorted(bad))
            rep.measurements["coherence"] = {"blocks": blocks, "nfft": nfft, **{k: audit[k] for k in (
                "live_channels", "excluded_channels", "frequency_band_hz", "permuted", "suspected_map", "moved_channels",
                "stated_cost", "best_cost", "sound_speed_coherence")}}
            if audit["permuted"]:
                rep.add("channel_permutation", "channels wired to other elements than stated: " + ", ".join(
                    f"channel {m['channel']} -> element {m['element']}" for m in audit["moved_channels"])
                    + f" (misfit {audit['stated_cost']:.4f} as stated, {audit['best_cost']:.4f} re-wired)")
            c_hat = audit["sound_speed_coherence"]
            if c_hat is not None and abs(c_hat - c_stated) > args.max_sound_speed_error:
                rep.add("sound_speed_mismatch", f"array baselines imply {c_hat:.1f} m/s, the sidecar says {c_stated:.1f} m/s")
    return times, sorted(bad)


def check_geometry(records, rep, live_channels, args):
    import numpy as np
    from gpusonar import simcal
    rec0 = records[0]
    h_stated = float(rec0.environment.water_depth)
    if not np.isfinite(h_stated) or args.skip_geometry:
        return
    geo = simcal.estimate_hydrophone_multipath_geometry(records, channels=live_channels or None, water_depth_m=h_stated)
    r_s, r_b = geo["estimated_surface_range_m"], geo["estimated_bottom_range_m"]
    rep.measurements["geometry"] = {"surface_range_m": r_s, "bottom_range_m": r_b, "stated_water_depth_m": h_stated,
                                    "sonar_depth_m": geo["scenario_sonar_depth_m"]}
    if r_b is None:
        rep.add("water_depth_unchecked", f"no bottom-bounce onset found (stated water depth {h_stated:g} m)")
        return
    h_ac = float(r_s + r_b) if r_s is not None else float(geo["scenario_sonar_depth_m"] + r_b)
    rep.measurements["geometry"]["acoustic_water_depth_m"] = h_ac
    if abs(h_ac - h_stated) > max(2.0, 0.08 * h_stated):
        rep.add("water_depth_mismatch", f"surface + bottom bounces give {h_ac:.1f} m, the sidecar says {h_stated:.1f} m")


def check_nav(args, times, cfg, rep):
    import numpy as np
    from gpusonar import trial_ingest
    track = trial_ingest.load_nav_track(args.nav, args.nav_map)
    start_ns = int(cfg.get("recording_start_ns", 0))
    tx_ns = [start_ns + int(round(t * 1e9)) for t in times]
    missing = [i for i, t in enumerate(tx_ns) if not track.covers(t)]
    dt = np.diff(track.t)
    rep.measurements["navigation"] = {"fixes": len(track), "rate_hz": track.rate_hz, "max_gap_s": float(dt.max()),
                                      "pings_not_covered": missing}
    if missing:
        rep.add("nav_not_covering_pings", f"{len(missing)} of {len(tx_ns)} transmits outside the log "
                                          "(recording_start_ns and the mapping's time offset on one clock?)")
    if track.rate_hz < 10.0:
        rep.add("nav_rate_low", f"{track.rate_hz:.1f} Hz")
    if float(dt.max()) > 5.0 * float(np.median(dt)):
        rep.add("nav_gap", f"largest gap {float(dt.max()):.3f} s against a median step of {float(np.median(dt)):.3f} s")


def validate(args) -> dict:
    import numpy as np
    from gpusonar import simcal, trial_ingest
    rep = Report()
    cfg = {}
    if args.sidecar:
        try:
            cfg = trial_ingest.load_yaml(args.sidecar)
        except (OSError, ValueError) as e:
            rep.add("sidecar_unreadable", f"sidecar: {type(e).__name__}")
            return rep.as_dict()
        except Exception as e:                        # noqa: BLE001 - yaml.YAMLError: name it, no traceback (sonar-s9mc)
            import yaml
            if not isinstance(e, yaml.YAMLError):
                raise
            mark = getattr(e, "problem_mark", None)
            where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
            what = " ".join(str(getattr(e, "problem", None) or type(e).__name__).split())[:120]
            rep.add("sidecar_unreadable", f"sidecar: YAML syntax error{where}: {what}")
            return rep.as_dict()
    if args.oculus or args.aris:
        frames = simcal.read_oculus_frames(args.oculus) if args.oculus else simcal.read_aris_frames(args.aris)
        rep.measurements["frames"] = {"count": int(frames.frames.shape[0]), "ranges": int(frames.frames.shape[1]),
                                      "beams": int(frames.frames.shape[2]), "vendor": frames.vendor}
        if args.scenario:
            prof = np.median(np.median(frames.frames, axis=2), axis=0)
            onset = simcal.check_fls_bottom_onset(frames.ranges_m, 10.0 * np.log10(np.maximum(prof, 1e-30)), args.scenario)
            rep.measurements["fls_onset"] = {k: onset.get(k) for k in ("estimated_bottom_onset_m", "expected_bottom_onset_m")}
            if onset.get("geometry_warning"):
                rep.add("fls_bottom_onset_mismatch", onset["geometry_warning"])
        return rep.as_dict()
    if args.log:
        from gpusonar import _gpusonar as core
        from gpusonar.sources import make_source
        src = make_source({"type": "container", "path": str(args.log)})
        records = [src.read(i) for i in range(min(len(src), args.max_pings))]
        for i, r in enumerate(records):
            v = core.validate(r)
            if not v.ok:
                first = next((ln for ln in str(v).splitlines() if ln.startswith("error")), "")
                rep.add("record_invalid", f"ping {i}: {v.error_count} error(s); {first.split(':')[1].strip() if ':' in first else ''}")
        x = np.concatenate([np.real(np.asarray(r.samples.array)) for r in records], axis=1)
        fs = float(records[0].samples.sample_rate)
        lens = [int(r.samples.n_samples) for r in records]
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]]) / fs
        full = float(records[0].metadata.adc_full_scale) or 1.0
        health = simcal.adc_health(x / full, fs, starts, min(lens) / fs)
        rep.measurements["adc"] = {k: health[k] for k in ("clip_fraction_in_windows", "dead_channels", "hot_channels")}
        if health["clip_fraction_in_windows"] > args.max_clip_fraction:
            rep.add("adc_clipping", f"{100 * health['clip_fraction_in_windows']:.2f} % of samples on the rail")
        for k in health["dead_channels"]:
            rep.add("dead_channel", f"channel {k}")
        for k in health["hot_channels"]:
            rep.add("hot_channel", f"channel {k}")
        live = [k for k in range(x.shape[0]) if k not in set(health["dead_channels"]) | set(health["hot_channels"])]
        check_geometry(records, rep, live, args)
        return rep.as_dict()

    # element data with a sidecar: .wav or a raw dump
    if not args.sidecar:
        raise SystemExit("validate_real_sidecar: --wav and --raw need --sidecar")
    side_dir = os.path.dirname(os.path.abspath(args.sidecar))
    try:
        if args.raw:
            raw = dict(cfg.get("raw") or {})
            for key, val in (("dtype", args.raw_dtype), ("n_channels", args.raw_channels), ("header_bytes", args.raw_header_bytes)):
                if val is not None:
                    raw[key] = val
            fs_side = cfg.get("sample_rate", cfg.get("fs"))
            if not _finite_number(fs_side):
                raise ValueError("a raw dump needs the sidecar's sample_rate")
            fs, audio, _bits = trial_ingest.read_daq(args.raw, raw=raw, sample_rate=float(fs_side))
        else:
            wav = args.wav or (os.path.join(side_dir, str(cfg["file"])) if "file" in cfg else None)
            if wav is None:
                raise ValueError("no --wav and no `file` in the sidecar")
            fs, audio, _bits = trial_ingest.read_wav(wav)
    except (OSError, ValueError, KeyError) as e:
        rep.add("sidecar_unreadable", f"recording: {type(e).__name__}: {str(e).split(':')[-1].strip()[:120]}")
        return rep.as_dict()
    monitor = (cfg.get("transmit") or {}).get("monitor_channel")
    elem = audio if monitor is None else np.delete(audio, int(monitor), axis=0)
    check_schema(cfg, rep, n_channels=elem.shape[0], sample_rate=fs)
    rep.measurements["recording"] = {"channels": int(audio.shape[0]), "element_channels": int(elem.shape[0]),
                                     "sample_rate_hz": fs, "duration_s": audio.shape[1] / fs}
    if "channel_count_mismatch" in rep.codes():
        return rep.as_dict()
    times, bad = check_audio(cfg, elem, fs, rep, args)
    if args.nav and args.nav_map:
        check_nav(args, times, cfg, rep)
    if not args.skip_geometry and math.isfinite(float((cfg.get("environment") or {}).get("water_depth", float("nan")))):
        side = dict(cfg)
        side.pop("raw", None)
        records, _summary = trial_ingest.ingest(audio, fs, side, name="preflight")
        if records:
            live = [k for k in range(elem.shape[0]) if k not in set(bad)]
            check_geometry(records[: args.max_pings], rep, live, args)
    return rep.as_dict()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--wav", help="multichannel .wav (else the sidecar's `file`, with --wav omitted give --sidecar only)")
    src.add_argument("--raw", help="raw interleaved dump; described by the sidecar's raw: {dtype, n_channels, header_bytes}")
    src.add_argument("--log", help="a container (.h5) of ping records")
    src.add_argument("--oculus", help="an Oculus .oculus log (beamformed frames)")
    src.add_argument("--aris", help="an ARIS .aris log (beamformed frames)")
    src.add_argument("--sidecar-only", action="store_true", help="read the recording named by the sidecar's `file`")
    ap.add_argument("--sidecar", help="the WAV sidecar YAML (docs/RECORD_FORMAT.md)")
    ap.add_argument("--raw-dtype", choices=["int16_le", "int24_le", "int32_le", "float32_le"])
    ap.add_argument("--raw-channels", type=int)
    ap.add_argument("--raw-header-bytes", type=int)
    ap.add_argument("--nav", help="vehicle navigation log (CSV or JSON lines)")
    ap.add_argument("--nav-map", help="its navadapter mapping (configs/nav/*.yaml)")
    ap.add_argument("--scenario", help="scenario for the FLS bottom-onset check of --oculus / --aris")
    ap.add_argument("--json", help="write the report here (no paths or samples in it)")
    ap.add_argument("--max-clip-fraction", type=float, default=0.01, help="error above this fraction on the rail (0.01, ours)")
    ap.add_argument("--max-sound-speed-error", type=float, default=15.0, help="m/s (15, ours)")
    ap.add_argument("--adc-window", type=float, help="s after transmit scanned for clipping (default: the ping window end)")
    ap.add_argument("--max-pings", type=int, default=20)
    ap.add_argument("--skip-geometry", action="store_true")
    args = ap.parse_args(argv)
    if args.sidecar_only and not args.sidecar:
        ap.error("--sidecar-only needs --sidecar")
    if (args.nav is None) != (args.nav_map is None):
        ap.error("--nav and --nav-map go together")
    report = validate(args)
    text = json.dumps(report, indent=1, default=float)
    if args.json:
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    print(f"validate_real_sidecar: {'OK' if report['ok'] else 'STOP'}; errors {report['errors']}; warnings {report['warnings']}")
    for d in report["diagnostics"]:
        print(f"  [{d['severity']}] {d['code']}: {d['message']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
