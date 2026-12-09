#!/usr/bin/env python3
"""Calibrate the simulator to a real log on the data box, in five stages, and export only what may leave it (CAL-3).

    tools/run_box_calibration.py --records trial_records.h5 --scenario fls_120k_transit --mode fls \\
        --levels relative --anchor noise --work-dir /data/run01_work --export-safe /data/run01_work/git_safe_export
    tools/run_box_calibration.py --records r.h5 --scenario-config start.yaml --mode fls --chain chain.yaml --target-free \\
        --wav capture.wav --sidecar capture.yaml --noise-recording passive.wav --work-dir W --export-safe W/export

Stages (each writes its result into --work-dir; the work dir and the records stay outside the repository):
  1. pre-flight: tools/validate_real_sidecar.py on --wav/--sidecar (stops on an error unless --force), the record
     validator on every ping; with --transponder-truth (YAML {source_positions: [[x, y, z], ...] one per ping, >= 3
     bearings}) the channel gain / phase / delay trim of gpusonar.calibrate.estimate_channel_errors, applied to the
     records (trimmed_records.h5);
  2. ambient noise: with --noise-recording (a passive recording or pre-ping stretch), gpusonar.sim.noise_fit.fit ->
     noise_model.h5 (receiver.ambient_noise: {model: fitted, file: ...});
  3. boundaries and texture: --mode fls: simcal.observe_records + calibrate_fls (NNLS of boundary offsets and noise),
     then k_clutter_fit.fit_k_clutter_texture on the imaged frames of the longest range run where the first boundary
     carries >= 80 % of the fitted profile, with each row's share so the Rayleigh rest is undone (k_shape; the value
     before that correction is k_shape_uncorrected); when that fit finds a K shape, calibrate_fls again on the same bases
     with k_shapes={0: shape}, which moves the first boundary by the K median correction (median over bearings of K
     against Rayleigh intensity: +1.06 dB at shape 2.5; --no-k-median-correction keeps the Rayleigh-basis offset); --mode hydrophones: simcal.calibrate_hydrophones (no texture fit: no image);
  4. live chain: with --chain (a live-chain YAML), the records through the Python and the C++ chain (LiveChain
     engine python / cpp): track ids, kinds and positions compared; detections per ping counted (false alarms per ping
     with --target-free, against the FLK-3 1.0e-3 budget); with --truth (YAML {x, y} of a fixed object) the track RMSE;
  5. export: with --export-safe DIR, only <slug>_overrides.yaml and <slug>_summary.json: aggregate numbers
     (offset_db, fit_rms_db, noise_level_db, k_shape, texture_corr_m, false_alarms_per_ping, track_rmse_m, levels_mode)
     from an allow-list, then checked again (assert_export_safe): no sample arrays, no file paths, no latitude /
     longitude, no time stamps. Anything else stays on the box.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))

FLK3_FALSE_ALARMS_PER_PING = 1.0e-3        # the FLK-3 budget (docs/STATUS.md; ours, the owner's requirement)
EXPORT_SUMMARY_KEYS = {
    "trial_slug": str, "mode": str, "levels_mode": str, "anchor": (str, type(None)), "fit_rms_db": float,
    "noise_level_db": (float, type(None)), "noise_constrained": bool, "boundaries": list, "k_shape": (float, type(None)),
    "k_shape_ci95": (list, type(None)), "k_shape_uncorrected": (float, type(None)), "mean_share_squared": (float, type(None)), "ks_k": (float, type(None)), "ks_rayleigh": (float, type(None)),
    "texture_corr_m": (float, type(None)), "texture_tau_s": (float, type(None)), "false_alarms_per_ping": (float, type(None)),
    "flk3_budget_met": (bool, type(None)), "track_rmse_m": (float, type(None)), "engines_agree": (bool, type(None)),
    "pings": int, "preflight_ok": (bool, type(None)), "channel_trim_rms_db": (float, type(None)),
}
EXPORT_BOUNDARY_KEYS = {"index": int, "offset_db": float, "share": float, "constrained": bool, "model": str,
                        "k_median_correction_db": float}
EXPORT_WORDS = re.compile(r"^[A-Za-z0-9_.:+\- ]{0,64}$")
COORD_KEYS = re.compile(r"(^|_)(lat|lon|lng|latitude|longitude|lla|gps|easting|northing|utm)($|_)", re.I)
TIME_KEYS = re.compile(r"(time_ns|timestamp|date|utc|epoch|recording_start)", re.I)
PATH_TEXT = re.compile(r"([/\\])|(\.(wav|h5|hdf5|yaml|yml|csv|json|bin|raw|sio|oculus|aris|npz|npy|tdms|pcap)\b)|(^~)", re.I)
COORD_TEXT = re.compile(r"[-+]?\d{1,3}\.\d{3,}\s*[,;/ ]\s*[-+]?\d{1,3}\.\d{3,}")
MAX_EXPORT_LIST = 8


class ExportViolation(ValueError):
    """What an export must not hold: raw samples, file paths, coordinates or time stamps."""


def assert_export_safe(obj, where="") -> None:
    """Raise ExportViolation naming every place in `obj` (dicts, lists, scalars) that holds a sample array (a list of
    more than 8 numbers, or any array), a path-like string, a latitude / longitude key or coordinate-like text, or a
    time-stamp key."""
    problems = []

    def walk(o, w):
        if isinstance(o, dict):
            for k, v in o.items():
                kw = f"{w}.{k}" if w else str(k)
                if COORD_KEYS.search(str(k)):
                    problems.append(f"coordinates: {kw}")
                if TIME_KEYS.search(str(k)):
                    problems.append(f"time stamp: {kw}")
                walk(v, kw)
        elif isinstance(o, (list, tuple)):
            if len(o) > MAX_EXPORT_LIST and all(isinstance(v, (int, float)) for v in o):
                problems.append(f"raw samples: {w} ({len(o)} numbers)")
            for i, v in enumerate(o):
                walk(v, f"{w}[{i}]")
        elif hasattr(o, "shape") and hasattr(o, "dtype"):
            problems.append(f"raw samples: {w} (array)")
        elif isinstance(o, str):
            if PATH_TEXT.search(o):
                problems.append(f"file path: {w}")
            if COORD_TEXT.search(o):
                problems.append(f"coordinates: {w}")
            if not EXPORT_WORDS.match(o):
                problems.append(f"free text: {w}")

    walk(obj, where)
    if problems:
        raise ExportViolation("; ".join(problems))


def _as(v, kinds):
    if isinstance(v, bool) or v is None:
        return v
    if float in (kinds if isinstance(kinds, tuple) else (kinds,)) and isinstance(v, (int, float)):
        return float(v) if math.isfinite(float(v)) else None
    return v


def sanitize_summary(summary: dict) -> dict:
    """Only the allow-listed aggregate keys of a calibration summary, with their types; everything else dropped."""
    out = {}
    for key, kinds in EXPORT_SUMMARY_KEYS.items():
        if key not in summary:
            continue
        v = _as(summary[key], kinds)
        if key == "boundaries":
            v = [{k: _as(b.get(k), t) for k, t in EXPORT_BOUNDARY_KEYS.items() if k in b} for b in (v or [])][:MAX_EXPORT_LIST]
        elif key == "k_shape_ci95" and v is not None:
            v = [float(x) if math.isfinite(float(x)) else None for x in list(v)[:2]]
        elif isinstance(v, str) and not EXPORT_WORDS.match(v):
            continue
        if v is None or isinstance(v, kinds if isinstance(kinds, tuple) else (kinds,)):
            out[key] = v
    return out


def sanitize_overrides(over: dict) -> dict:
    """Only the scenario keys a calibration sets: reverberation[i] offset_db / k_shape / correlation_length_m /
    decorrelation_time_s and receiver.ambient_noise.level_db."""
    keep = ("offset_db", "k_shape", "correlation_length_m", "decorrelation_time_s")
    out = {}
    items = []
    for item in (over.get("reverberation") or [])[:MAX_EXPORT_LIST]:
        items.append({k: (round(float(item[k]), 3) if isinstance(item[k], (int, float)) and not isinstance(item[k], bool) else None)
                      for k in keep if k in item})
    if items:
        out["reverberation"] = items
    lvl = (((over.get("receiver") or {}).get("ambient_noise")) or {}).get("level_db")
    if isinstance(lvl, (int, float)) and math.isfinite(float(lvl)):
        out["receiver"] = {"ambient_noise": {"level_db": round(float(lvl), 2)}}
    return out


def export_safe(directory, slug: str, summary: dict, overrides: dict) -> tuple[Path, Path]:
    from gpusonar.simcal import format_overrides_yaml
    if not EXPORT_WORDS.match(slug) or "/" in slug or not slug:
        raise ExportViolation("the trial slug must be a short plain name")
    s = sanitize_summary(dict(summary, trial_slug=slug))
    o = sanitize_overrides(overrides)
    assert_export_safe(s)
    assert_export_safe(o)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    js, ym = directory / f"{slug}_summary.json", directory / f"{slug}_overrides.yaml"
    js.write_text(json.dumps(s, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    ym.write_text(f"# {slug}: calibration overrides from run_box_calibration; aggregate values only\n"
                  + format_overrides_yaml(o), encoding="utf-8")
    import yaml

    from gpusonar.config import _Loader
    assert_export_safe(json.loads(js.read_text(encoding="utf-8")))          # what is on disk, read back
    assert_export_safe(yaml.load(ym.read_text(encoding="utf-8"), Loader=_Loader))  # noqa: S506 (a SafeLoader subclass)
    return js, ym


# --- the stages ----------------------------------------------------------------------------------------------------

def stage_preflight(args, records, log):
    import numpy as np
    from gpusonar import _gpusonar as core
    out = {"preflight_ok": None, "records_invalid": 0}
    if args.wav and args.sidecar:
        import validate_real_sidecar as v
        ns = argparse.Namespace(
            wav=args.wav, raw=None, log=None, oculus=None, aris=None, sidecar_only=False, sidecar=args.sidecar, raw_dtype=None,
            raw_channels=None, raw_header_bytes=None, nav=None, nav_map=None, scenario=None, json=None, max_clip_fraction=0.01,
            max_sound_speed_error=15.0, adc_window=None, max_pings=20, skip_geometry=False)
        rep = v.validate(ns)
        (Path(args.work_dir) / "preflight.json").write_text(json.dumps(rep, indent=1, default=float) + "\n")
        out["preflight_ok"] = bool(rep["ok"])
        out["preflight_errors"] = rep["errors"]
        log(f"stage 1: pre-flight {'OK' if rep['ok'] else 'errors ' + str(rep['errors'])}")
        if not rep["ok"] and not args.force:
            raise SystemExit("stage 1 stopped the run (give --force to go on regardless)")
    out["records_invalid"] = sum(0 if core.validate(r).ok else 1 for r in records)
    if out["records_invalid"]:
        raise SystemExit(f"stage 1: {out['records_invalid']} record(s) fail the record validator")
    if args.transponder_truth:
        from gpusonar import calibrate, trial_ingest
        truth = trial_ingest.load_yaml(args.transponder_truth)
        pos = [np.asarray(p, dtype=float) for p in truth["source_positions"]]
        if len(pos) < 3:
            raise SystemExit("--transponder-truth needs at least three source positions (bearings)")
        errs = calibrate.estimate_channel_errors(records[: len(pos)], pos[: len(records)])
        for r in records:
            calibrate.store_calibration(r, errs)
        trial_ingest.write_records(Path(args.work_dir) / "trimmed_records.h5", records)
        gains = 20.0 * np.log10(np.maximum(np.abs(np.asarray(errs.gain, dtype=float)), 1e-12))
        out["channel_trim_rms_db"] = float(np.sqrt(np.mean((gains - gains.mean()) ** 2)))
        log(f"stage 1: channel trim, gain spread {out['channel_trim_rms_db']:.2f} dB RMS")
    return out


def stage_noise(args, log):
    if not args.noise_recording:
        log("stage 2: no --noise-recording; the noise level comes from stage 3's fit")
        return {}
    from gpusonar.sim import noise_fit
    model = noise_fit.fit(noise_fit.load_recording(args.noise_recording))
    path = Path(args.work_dir) / "noise_model.h5"
    model.save(str(path))
    log(f"stage 2: noise model -> {path.name}")
    return {"noise_model_written": True}


def texture_rows(ranges, bin_ranges, share, min_share: float = 0.8):
    """The fine `ranges` of the longest contiguous run of profile bins (centres `bin_ranges`) whose `share` (the first
    boundary's share of the fitted profile) is at least `min_share`; all False when no bin qualifies. Each fine range
    belongs to its nearest bin centre. A run, not every qualifying bin: the texture fit's detrending and range-lag
    correlation need contiguous rows (sonar-audit: before, the span from the first to the last qualifying bin was used,
    taking in the bins between where another boundary dominates)."""
    import numpy as np
    ranges, bin_ranges, share = (np.asarray(v, dtype=float) for v in (ranges, bin_ranges, share))
    ok = share >= float(min_share)
    if not ok.any():
        return np.zeros(len(ranges), dtype=bool)
    best, start = (0, 0), None
    for k, flag in enumerate(np.append(ok, False)):
        if flag and start is None:
            start = k
        elif not flag and start is not None:
            if k - start > best[1] - best[0]:
                best = (start, k)
            start = None
    mids = 0.5 * (bin_ranges[1:] + bin_ranges[:-1])
    nearest = np.searchsorted(mids, ranges)
    return (nearest >= best[0]) & (nearest < best[1])


def stage_boundaries(args, records, cfg, log):
    import numpy as np
    from gpusonar import _gpusonar as core
    from gpusonar import k_clutter_fit, recon, simcal
    backend = core.Backend.Cuda if args.backend == "cuda" else core.Backend.Host
    ranges = np.arange(args.ranges[0], args.ranges[1], args.ranges[2])
    bearings = np.radians(np.arange(args.bearings[0], args.bearings[1] + 1e-9, args.bearings[2]))
    if args.mode == "hydrophones":
        cal = simcal.calibrate_hydrophones(records, cfg, levels=args.levels, anchor=args.anchor, backend=backend)
        bounds = [{"index": i, "offset_db": b["offset_db"], "share": b["share"], "constrained": b["constrained"],
                   "model": str(b.get("model", ""))} for i, b in enumerate(cal.boundaries)]
        noise = cal.reference_noise_level_db + cal.noise_offset_db if cal.noise_constrained and cal.noise_offset_db is not None else None
        log("stage 3: hydrophone calibration\n" + cal.report())
        return {"fit_rms_db": cal.fit_rms_db, "noise_level_db": noise, "noise_constrained": bool(cal.noise_constrained),
                "boundaries": bounds, "anchor": getattr(cal, "anchor", None)}, cal.overrides(), None
    obs = simcal.observe_records(records, ranges, bearings, levels=args.levels, backend=backend)
    cal = simcal.calibrate_fls(obs, cfg, anchor=args.anchor, backend=backend)
    log("stage 3: boundary and noise fit\n" + cal.report())

    def fls_summary(cal):
        bounds = [{"index": i, "offset_db": b["offset_db"], "share": b["share"], "constrained": b["constrained"],
                   "model": str(b["model"])} | ({"k_median_correction_db": b["k_median_correction_db"]}
                                                if "k_median_correction_db" in b else {})
                  for i, b in enumerate(cal.boundaries)]
        noise = (cal.reference_noise_level_db + cal.noise_offset_db
                 if cal.noise_constrained and cal.noise_offset_db is not None else None)
        return {"fit_rms_db": cal.fit_rms_db, "noise_level_db": noise, "noise_constrained": bool(cal.noise_constrained),
                "boundaries": bounds, "anchor": cal.anchor}

    summary = fls_summary(cal)
    over = cal.overrides()
    # Texture: the range bins where the first boundary carries >= 80 % of the fitted profile.
    share0 = 10 ** ((cal.parts_db["boundary:0"] - cal.fitted_db) / 10.0) if cal.parts_db and "boundary:0" in cal.parts_db else None
    kfit = None
    if share0 is not None and np.any(share0 >= 0.8):
        rows = texture_rows(ranges, cal.ranges, share0, 0.8)
        r_ok = ranges[rows]
        frames = []
        for rec in records:
            img = recon.fan_image([rec.copy()], ranges[rows], bearings, interp="linear", window="hann", backend=backend)
            frames.append(np.abs(np.asarray(img.image)) ** 2)
        frames = np.asarray(frames)
        if frames.shape[1] != rows.sum():
            frames = np.swapaxes(frames, 1, 2)
        # Each row's share of the first boundary, so the fit can undo the Rayleigh rest (noise, other boundaries)
        # that makes the band read less spiky than the bed (sonar-s9mc; k_clutter_fit row_share).
        row_share = np.interp(ranges[rows], cal.ranges, np.clip(share0, 0.0, 1.0))
        kfit = k_clutter_fit.fit_k_clutter_texture(frames, ranges[rows], bearings, registered=False, seed=args.seed,
                                                   row_share=row_share)
        if kfit.k_shape is not None and not args.no_k_median_correction:
            # The profile is a median over bearings; a K bed's median lies below a Rayleigh basis's of the same mean
            # power (sonar-s9mc): refit with the first boundary's basis scaled for the fitted shape, same bases.
            before = cal.boundaries[0]["offset_db"]
            cal = simcal.calibrate_fls(obs, cfg, anchor=args.anchor, backend=backend, k_shapes={0: kfit.k_shape},
                                       bases=cal.bases)
            summary.update(fls_summary(cal))
            over = cal.overrides()
            log(f"stage 3: K median correction for k_shape {kfit.k_shape:.2f}: first boundary {before:+.2f} -> "
                f"{cal.boundaries[0]['offset_db']:+.2f} dB\n" + cal.report())
        summary.update({k: v for k, v in kfit.summary().items() if k in ("k_shape", "k_shape_ci95", "ks_k", "ks_rayleigh",
                                                                       "texture_corr_m", "texture_tau_s",
                                                                       "k_shape_uncorrected", "mean_share_squared")})
        ko = kfit.overrides(0)
        item = over["reverberation"][0]
        for k in ("k_shape", "correlation_length_m", "decorrelation_time_s"):
            if ko.get(k) is not None:
                item[k] = ko[k]
        log(f"stage 3: K texture over {r_ok.min():.0f}-{r_ok.max():.0f} m: k_shape {kfit.k_shape} "
            f"(uncorrected {kfit.k_shape_uncorrected}, mean share^2 {kfit.mean_share_squared}), texture_corr_m {kfit.texture_corr_m}, KS {kfit.ks_k:.3f} (Rayleigh {kfit.ks_rayleigh:.3f}); " + "; ".join(kfit.notes))
    else:
        log("stage 3: no range where the first boundary dominates: no texture fit")
    return summary, over, kfit


def stage_live(args, records, log):
    import numpy as np
    if not args.chain:
        log("stage 4: no --chain: live chain not run")
        return {}
    from gpusonar import trial_ingest
    from gpusonar.live import LiveChain
    cfg = trial_ingest.load_yaml(args.chain)
    reports = {}
    for engine in ("python", "cpp"):
        with LiveChain(dict(cfg, engine=engine)) as chain:
            reports[engine] = chain.run([r.copy() for r in records])
    agree = True
    for a, b in zip(reports["python"], reports["cpp"]):
        if len(a["detections"]) != len(b["detections"]):
            agree = False
        ta, tb = a["tracks"], b["tracks"]
        if [(t["id"], t["kind"]) for t in ta] != [(t["id"], t["kind"]) for t in tb]:
            agree = False
        elif any(np.hypot(x["x"] - y["x"], x["y"] - y["y"]) > 0.5 for x, y in zip(ta, tb)):
            agree = False
    dets = [len(rep["detections"]) for rep in reports["python"]]
    out = {"engines_agree": agree, "detections_per_ping": float(np.mean(dets))}
    if args.target_free:
        out["false_alarms_per_ping"] = float(np.mean(dets))
        out["flk3_budget_met"] = bool(out["false_alarms_per_ping"] <= FLK3_FALSE_ALARMS_PER_PING)
    if args.truth:
        t = trial_ingest.load_yaml(args.truth)
        last = reports["python"][-1]["tracks"]
        if last:
            d = [float(np.hypot(tr["x"] - float(t["x"]), tr["y"] - float(t["y"]))) for tr in last]
            out["track_rmse_m"] = float(np.sqrt(np.mean(np.square(min(d)))))
    log(f"stage 4: engines agree {agree}; detections per ping {out['detections_per_ping']:.3f}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", required=True, help="ping records (.h5), e.g. from tools/ingest_trial_log.py")
    sc = ap.add_mutually_exclusive_group(required=True)
    sc.add_argument("--scenario", help="the starting scenario, by name")
    sc.add_argument("--scenario-config", help="the starting scenario, as a resolved YAML file")
    ap.add_argument("--mode", choices=["fls", "hydrophones"], default="fls")
    ap.add_argument("--levels", choices=["absolute", "relative"], default="relative",
                    help="relative unless source level, sensitivity and gains are all confirmed")
    ap.add_argument("--anchor", default="noise", help="relative levels: noise or boundary:0")
    ap.add_argument("--ranges", type=float, nargs=3, default=[25.0, 295.0, 0.06], metavar=("FIRST", "LAST", "STEP"))
    ap.add_argument("--bearings", type=float, nargs=3, default=[-40.0, 40.0, 1.0], metavar=("FIRST", "LAST", "STEP"), help="deg")
    ap.add_argument("--max-pings", type=int, default=20)
    ap.add_argument("--backend", choices=["auto", "host", "cuda"], default="auto")
    ap.add_argument("--wav", help="stage 1: the raw recording")
    ap.add_argument("--sidecar", help="stage 1: its sidecar")
    ap.add_argument("--force", action="store_true", help="go on past a pre-flight error")
    ap.add_argument("--transponder-truth", help="stage 1: YAML {source_positions: [[x, y, z], ...]} for the channel trim")
    ap.add_argument("--noise-recording", help="stage 2: a passive recording for the noise model")
    ap.add_argument("--chain", help="stage 4: live-chain YAML")
    ap.add_argument("--target-free", action="store_true", help="stage 4: every detection is a false alarm")
    ap.add_argument("--truth", help="stage 4: YAML {x, y} of a fixed object, for the track RMSE")
    ap.add_argument("--work-dir", required=True, help="outside the repository")
    ap.add_argument("--export-safe", help="stage 5: directory for <slug>_overrides.yaml and <slug>_summary.json")
    ap.add_argument("--trial-slug", default="trial", help="plain short name for the exported files")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-k-median-correction", action="store_true",
                    help="stage 3: keep the Rayleigh-basis offsets when the texture fit finds a K shape (by default "
                         "the first boundary is refitted with its basis scaled by the K median ratio, sonar-s9mc)")
    args = ap.parse_args(argv)
    work = Path(args.work_dir).resolve()
    if ROOT in work.parents or work == ROOT:
        ap.error("--work-dir lies inside the repository: work files stay outside it")
    work.mkdir(parents=True, exist_ok=True)
    if args.backend == "auto":
        from gpusonar import _gpusonar as core
        args.backend = "cuda" if getattr(core, "cuda_available", lambda: False)() else "host"
    lines = []

    def log(msg):
        lines.append(msg)
        print(msg, flush=True)

    from gpusonar.config import load_scenario_config
    from gpusonar.sources import make_source
    from gpusonar import trial_ingest
    cfg = load_scenario_config(args.scenario) if args.scenario else trial_ingest.load_yaml(args.scenario_config)
    src = make_source({"type": "container", "path": str(args.records)})
    records = [src.read(i) for i in range(min(len(src), args.max_pings))]
    summary = {"mode": args.mode, "levels_mode": args.levels, "pings": len(records)}
    summary.update({k: v for k, v in stage_preflight(args, records, log).items() if k in EXPORT_SUMMARY_KEYS})
    stage_noise(args, log)
    s3, overrides, _kfit = stage_boundaries(args, records, cfg, log)
    summary.update(s3)
    summary.update({k: v for k, v in stage_live(args, records, log).items() if k in EXPORT_SUMMARY_KEYS})
    (work / "calibration_summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    from gpusonar.simcal import format_overrides_yaml
    (work / "calibration_overrides.yaml").write_text(format_overrides_yaml(overrides))
    (work / "calibration.log").write_text("\n".join(lines) + "\n")
    if args.export_safe:
        js, ym = export_safe(args.export_safe, args.trial_slug, summary, overrides)
        log(f"stage 5: exported {js.name} and {ym.name} (aggregate values only, checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
