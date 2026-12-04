#!/usr/bin/env python3
"""The sweep's Doppler bank (D4) end to end through the live chain, both engines: each target's margin, detection and
track with the bank off and on, the false detections on the scene's background, and the cost a ping.

    tools/doppler_bank_eval.py SCENE [--pings 6] [--engines python cpp] [--background 4] [--max-rate 3.0] [--combine max|cfar]
                               [--cache DIR] [--truth-at ping|reflection] [--gate-range-m 60] [--json FILE]
                               [--backend host|cuda|auto] [--sim-backend host|cuda] [--set KEY=VALUE ...] [--off-only]
                               [--chain-set KEY=VALUE ...]

What is run (ours). The scene as shipped (`configs/scenarios/SCENE.yaml`, its own seed and pings; the eigenray scenes
need GPUSONAR_BELLHOP) is simulated once; its records go through `LiveChain` with the deployment defaults (bearings -40
to 40 degrees every 0.5, backprojection, multiscale detector, sizes derived from the sonar; host backend), engine by
engine, without the bank and with `doppler: {mode: sweep_bank, max_range_rate_m_s: --max-rate, combine: --combine}` (max:
D4's maximum over hypotheses; cfar: D3's per-(beam, hypothesis) normalisation, its thresholds at the budget divided by the
hypotheses per beam). Per target and ping:

- the detection it gives: the strongest detection within 60 m of range and 1.5 degrees of bearing of where the target
  is at that ping (its centre, as seen from the platform at that ping: slant range from the platform, bearing from
  broadside towards the direction the array's elements run, i.e. atan2(north, east) for a platform heading north);
- its margin over the detector's threshold: snr_db (its strongest sample over the detector's background) less the
  single-sample test's threshold of the plan in use (`threshold_db` of the plan's first scale, which carries the bank's
  shift when the bank is on). Off -> on: the gross change is that of snr_db (the background of the maximum map is
  higher than one map's: part of the gain goes there); the net change is that of the margin (the threshold moved by
  the measured shift as well: the false-alarm rate held);
- whether a track is within 100 m of the target at the last ping, and its class.

The background: the scene with its targets removed (reverberation and noise as the scene has them, new draws), --background
pings, counted at the default budget and at 3 false detections a ping (cfar.false_alarms_per_ping), bank off and on.

Cost: the chain's processing_seconds a ping (the first ping left out), per engine, off and on.

`--truth-at reflection` (default `ping`, as every committed run): each target's truth is taken where it is when the
pulse reaches it (one-way delay R / c after the ping, the platform at that time too) instead of at the ping's time: at
12 km that is 8 s, 45 m for a target closing at 5.6 m/s. `--gate-range-m` (default 60): the range gate about the
target's centre (a 100 m hull seen bow-on puts its nearest highlight 50 m short of the centre, and the sweep's
range-Doppler coupling moves it f0 T (2 r / c) / B further).

`--cache DIR`: the simulated records (the scene's and the background's) are kept there as container files and read back
on the next run, by tools/doppler_tone_eval.py's `simulate` (the same file names: the two tools share a scene's records).

Opt-in, as tools/doppler_tone_eval.py has them (without them the tool runs and writes what it did): `--backend` the chain's
backend (default host), `--sim-backend` the simulator's (default host); `--set KEY=VALUE` changes the scene before anything
runs (KEY dotted into the scenario, VALUE read as YAML; doppler_tone_eval.apply_sets): e.g. another transmit,
`--set sonar_overrides.transmit.waveform.duration=4.0` or `--set sonar_overrides.transmit.waveform.type=sampled --set
sonar_overrides.transmit.waveform.source=hfm` (docs/tasks/DOPPLER.md "HFM"); the cache's file names carry the changes.
`--off-only`: the chain without the bank only (for a transmit the bank refuses: it takes a linear sweep only). The result
names the backends, the changes and `off_only` when any of these is given.

`--chain-set KEY=VALUE` (opt-in, repeatable): a key of the chain's configuration (dotted, VALUE read as YAML) set for every
chain this tool runs, the background's too: e.g. `--chain-set elevation={}` for an array of stacked rows, whose rows'
maps the chain then adds in power (the detector the planner's threshold for those rows assumes: buildspec.detection).
Without it the chain is the deployment default, as before. The result names the changes (`chain_set`).

`--chain-build BUILD` (opt-in, issue sonar-esy9): every chain this tool runs, the background's too, is the build's DEPLOYED
chain (`buildspec.chain_config` of configs/builds/BUILD.yaml, what its deployment file holds: bearings -60 to 60 degrees,
its `elevation` with the climatology profile, its `cfar` with the hull scale `hull_span_m: 100.0`), less `sync` (the
simulated records carry no synchronisation burst) and `coverage` (the coverage picture changes no detection and costs a
ping's time), with `engine` and `backend` as given; `--chain-set` is applied over it (e.g. `--chain-set
cfar.hull_span_m=0.0`: the same chain without the hull scale). The records are then given what the vehicle's navigation
sends (as tools/depth_range_sweep.py --deployed): an attitude history from the transmit to past the last echo (else the
chain charges the attitude rate's sigma over 16 s of travel at 12 km) and the own-ship sound-speed reading (the water's at
the vehicle). Each ping of a target then carries the detection's depth and its sigma (`depth_m`, `depth_sigma_m`). The
result names the build (`chain_build`). Without it, everything is as before.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from gpusonar.config import load_scenario_config  # noqa: E402
from gpusonar.live import LiveChain  # noqa: E402
from gpusonar.sim.simulator import run_scenario  # noqa: E402

GATE_RANGE_M, GATE_BEARING_DEG, TRACK_GATE_M = 60.0, 1.5, 100.0
BACKEND = "host"      # --backend: the chain's
CHAIN_SETS: list = []  # --chain-set: KEY=VALUE changes to every chain's configuration
CHAIN_BUILD = None     # --chain-build: the build whose deployed chain every chain starts from (None: the chain's defaults)


def say(text: str) -> None:
    print(text, flush=True)


def centre(item) -> np.ndarray:
    if "positions" in item:
        return np.mean(np.asarray(item["positions"], dtype=float), axis=0)
    return np.asarray(item["origin"], dtype=float)


def truth(cfg: dict, n: int, sound_speed: float | None = None) -> dict:
    """Per target label: per ping (slant range m, bearing deg, x north, y east, range rate m/s opening) from the platform.
    With `sound_speed`, at the time the pulse reaches the target (the ping's time plus the one-way delay, from the
    ping-time range) instead of at the ping's time."""
    plat = cfg.get("platform", {})
    p0, vp = np.asarray(plat.get("position", [0, 0, 0]), dtype=float), np.asarray(plat.get("velocity", [0, 0, 0]), dtype=float)
    dt = float(cfg.get("pings", {}).get("interval", 1.0))
    out = {}
    for item in cfg.get("scene", []):
        label = item.get("label")
        if not label:
            continue
        c0, v = centre(item), np.asarray(item.get("velocity", [0, 0, 0]), dtype=float)
        rows = []
        for i in range(n):
            t = i * dt
            if sound_speed:
                t += float(np.linalg.norm((c0 + v * t) - (p0 + vp * t))) / float(sound_speed)
            p, c = p0 + vp * t, c0 + v * t
            d = c - p
            u = d / np.linalg.norm(d)
            rows.append({"range": float(np.linalg.norm(d)), "bearing": float(np.degrees(np.arctan2(d[0], d[1]))), "x": float(c[0]), "y": float(c[1]),
                         "range_rate": float((v - vp) @ u), "depth": float(c[2])})
        out[label] = rows
    return out


def build_chain(build: str) -> dict:
    """The deployed chain of a build (`buildspec.chain_config`, what its deployment file holds) less `sync` and `coverage`."""
    from gpusonar import buildspec as bs
    cfg = bs.chain_config(bs.load(build), sync=False)
    cfg.pop("sync", None)
    cfg.pop("coverage", None)
    return cfg


def with_navigation(records) -> list:
    """Copies of `records` with what the vehicle's navigation sends (tools/depth_range_sweep.py --deployed): an attitude
    history over the record and the own-ship sound-speed reading."""
    import depth_range_sweep
    from gpusonar import live as live_mod
    out = []
    for r in records:
        r = r.copy()
        depth_range_sweep.attitude_history(r, float(r.transmit.waveform.duration))
        live_mod.apply_nav_facts(r, {**live_mod.nav_facts(r), "sound_speed_measured": 1})
        out.append(r)
    return out


def chain_config(engine: str, bank: bool, max_rate: float, budget: float | None = None, combine: str = "max") -> dict:
    cfg = build_chain(CHAIN_BUILD) if CHAIN_BUILD else {}
    cfg.update(engine=engine, backend=BACKEND)
    if bank:
        cfg["doppler"] = {"mode": "sweep_bank", "max_range_rate_m_s": max_rate, "report": True}
        if combine != "max":
            cfg["doppler"]["combine"] = combine
    if budget is not None:
        cfg["cfar"] = dict(cfg.get("cfar") or {}, false_alarms_per_ping=budget) if CHAIN_BUILD else {"false_alarms_per_ping": budget}
    if CHAIN_SETS:
        import yaml
        for item in CHAIN_SETS:
            key, sep, value = item.partition("=")
            if not sep or not key:
                raise ValueError(f"--chain-set {item!r}: KEY=VALUE")
            *path, last = key.split(".")
            node = cfg
            for k in path:
                node = node.setdefault(k, {})
            node[last] = yaml.safe_load(value)
    return cfg


def _collect_all_tracks(records, chain: LiveChain, last_report: dict) -> list[dict]:
    from gpusonar.recon import fls as _fls
    origin0 = _fls.array_frame(records[0])[0] if records else np.zeros(3)
    confirmed_by_id = {int(t["id"]): t for t in last_report.get("tracks", [])}
    after = ((chain.chain_taps or {}).get("tracker") or {}).get("after") or []
    out = []
    for tr in after:
        tid = int(tr["id"])
        if tid in confirmed_by_id:
            c = confirmed_by_id[tid]
            out.append({"id": tid, "status": "confirmed", "confirmed": True, "hits": int(tr["hits"]), "misses": int(tr["misses"]),
                        "kind": c.get("kind"), "x": float(c["x"]), "y": float(c["y"]), "vx": float(c["vx"]), "vy": float(c["vy"])})
        else:
            st = tr["state"]
            out.append({"id": tid, "status": "tentative", "confirmed": False, "hits": int(tr["hits"]), "misses": int(tr["misses"]),
                        "kind": None, "x": float(st[1] + origin0[0]), "y": float(st[0] + origin0[1]),
                        "vx": float(st[3]), "vy": float(st[2])})
    return out


def run_chain(records, cfg: dict, with_tracks: bool = False):
    reports, seconds, thresholds = [], [], []
    all_tracks = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with LiveChain(cfg, taps={"chain": ["tracker"]} if with_tracks else None) as chain:
            for r in records:
                t = time.perf_counter()
                rep = chain.process(r.copy())
                seconds.append(time.perf_counter() - t)
                reports.append(rep)
                thresholds.append(float(chain.detector["scales"][0]["threshold_db"]))
            if not cfg.get("doppler"):
                bank = None
            elif cfg["engine"] == "python":
                bank = json.loads(chain._bank["json"])
            else:
                bank = json.loads(chain._cpp.doppler())
            if with_tracks and reports:
                all_tracks = _collect_all_tracks(records, chain, reports[-1])
    if with_tracks:
        return reports, seconds, thresholds, bank, all_tracks
    return reports, seconds, thresholds, bank


def per_target(reports, thresholds, truths: dict) -> dict:
    out = {}
    for label, rows in truths.items():
        pings = []
        for rep, thr, tr in zip(reports, thresholds, rows):
            near = [d for d in rep["detections"] if abs(d["range_m"] - tr["range"]) < GATE_RANGE_M and abs(d["bearing_deg"] - tr["bearing"]) < GATE_BEARING_DEG]
            d = max(near, key=lambda q: q["snr_db"]) if near else None
            pings.append({"snr_db": d["snr_db"] if d else None, "threshold_db": thr, "margin_db": d["snr_db"] - thr if d else None,
                          "range_rate_m_s": d.get("range_rate_m_s") if d else None, "true_range_rate_m_s": tr["range_rate"],
                          "range_error_m": d["range_m"] - tr["range"] if d else None})       # the detection's range less the truth's (D-256: the HFM's bias)
            if CHAIN_BUILD:                                   # --chain-build: the deployed chain's depth and its sigma
                pings[-1].update(depth_m=d.get("depth_m") if d else None, depth_sigma_m=d.get("depth_sigma_m") if d else None,
                                 true_depth_m=tr.get("depth"))
        last, tr = reports[-1], rows[len(reports) - 1]
        tracks = [t for t in last["tracks"] if np.hypot(t["x"] - tr["x"], t["y"] - tr["y"]) < TRACK_GATE_M]
        out[label] = {"pings": pings, "detected": sum(p["snr_db"] is not None for p in pings),
                      "tracked": bool(tracks), "kind": tracks[0]["kind"] if tracks else None,
                      "track_error_m": float(min(np.hypot(t["x"] - tr["x"], t["y"] - tr["y"]) for t in tracks)) if tracks else None}
    return out


def summary(a: dict, b: dict) -> dict:
    """Off (a) -> on (b) for one target: mean over the pings both detect."""
    both = [(p, q) for p, q in zip(a["pings"], b["pings"]) if p["snr_db"] is not None and q["snr_db"] is not None]
    if not both:
        return {"pings_both": 0}
    gross = float(np.mean([q["snr_db"] - p["snr_db"] for p, q in both]))
    net = float(np.mean([q["margin_db"] - p["margin_db"] for p, q in both]))
    return {"pings_both": len(both), "margin_off_db": float(np.mean([p["margin_db"] for p, _ in both])),
            "margin_on_db": float(np.mean([q["margin_db"] for _, q in both])), "gross_db": gross, "net_db": net,
            "detected_off": a["detected"], "detected_on": b["detected"], "tracked_off": a["tracked"], "tracked_on": b["tracked"],
            "kind_off": a["kind"], "kind_on": b["kind"],
            "range_rate_on": [q["range_rate_m_s"] for _, q in both], "true_range_rate": [q["true_range_rate_m_s"] for _, q in both]}


def off_summary(a: dict) -> dict:
    """Bank off only (--off-only): the mean margin over the pings detected."""
    got = [p for p in a["pings"] if p["snr_db"] is not None]
    return {"pings_off": len(got), "margin_off_db": float(np.mean([p["margin_db"] for p in got])) if got else None,
            "detected_off": a["detected"], "tracked_off": a["tracked"], "kind_off": a["kind"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene")
    ap.add_argument("--pings", type=int)
    ap.add_argument("--engines", nargs="+", default=["python", "cpp"], choices=["python", "cpp"])
    ap.add_argument("--background", type=int, default=4)
    ap.add_argument("--max-rate", type=float, default=3.0)
    ap.add_argument("--combine", default="max", choices=["max", "cfar"])
    ap.add_argument("--json")
    ap.add_argument("--cache", help="a directory: keep the simulated records there and read them back on the next run")
    ap.add_argument("--truth-at", default="ping", choices=["ping", "reflection"])
    ap.add_argument("--gate-range-m", type=float, default=60.0)
    ap.add_argument("--backend", default="host", choices=["host", "cuda", "auto"], help="the chain's backend (default host)")
    ap.add_argument("--sim-backend", default="host", choices=["host", "cuda"], help="the simulator's backend (default host)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="change the scene before anything runs")
    ap.add_argument("--off-only", action="store_true", help="the chain without the bank only (a transmit the bank refuses)")
    ap.add_argument("--chain-set", action="append", default=[], metavar="KEY=VALUE", help="change the chain's configuration (every chain run)")
    ap.add_argument("--chain-build", help="every chain starts from this build's deployed chain (configs/builds/BUILD.yaml), "
                                          "the records carry the vehicle's navigation (attitude, own-ship sound speed)")
    a = ap.parse_args(argv)
    global GATE_RANGE_M, BACKEND, CHAIN_SETS, CHAIN_BUILD
    GATE_RANGE_M, BACKEND, CHAIN_SETS, CHAIN_BUILD = a.gate_range_m, a.backend, list(a.chain_set), a.chain_build
    sys.path.insert(0, str(ROOT / "tools"))
    import doppler_tone_eval                           # imported here: it imports this module's truth()
    sim = None
    if a.cache or a.sim_backend != "host" or a.set:
        doppler_tone_eval.CACHE = a.cache
        doppler_tone_eval.SIM_BACKEND = a.sim_backend
        sim = doppler_tone_eval.simulate              # pops the --set marker before simulating; caches when --cache
    cfg = doppler_tone_eval.apply_sets(load_scenario_config(a.scene, expand=False), a.set)
    if a.pings:
        cfg["pings"] = dict(cfg.get("pings", {}), count=int(a.pings))
    t0 = time.time()
    if sim is not None:
        records = sim(cfg)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            records = run_scenario(copy.deepcopy(cfg)).records
    say(f"{a.scene}: {len(records)} pings simulated in {time.time() - t0:.0f} s, {records[0].samples.n_channels} channels")
    if CHAIN_BUILD:
        records = with_navigation(records)
    truths = truth(cfg, len(records), float(records[0].environment.sound_speed) if a.truth_at == "reflection" else None)
    result = {"scene": a.scene, "pings": len(records), "channels": int(records[0].samples.n_channels), "max_range_rate_m_s": a.max_rate,
              "combine": a.combine, "truth_at": a.truth_at, "gate_range_m": GATE_RANGE_M, "engines": {}, "background": {}}
    if a.backend != "host" or a.sim_backend != "host" or a.set or a.off_only:
        w = records[0].transmit.waveform
        result.update(backend=a.backend, sim_backend=a.sim_backend, set=a.set, off_only=a.off_only,
                      transmit={"type": str(w.type).split(".")[-1], "f_start": w.f_start, "f_stop": w.f_stop, "duration": w.duration,
                                "source_level_db_peak": w.source_level_db})
    if a.chain_set:
        result["chain_set"] = list(a.chain_set)
    if CHAIN_BUILD:
        result["chain_build"] = CHAIN_BUILD
        result["own_depth_m"] = float(cfg.get("platform", {}).get("position", [0, 0, 0])[2])
    banks = (False,) if a.off_only else (False, True)
    for engine in a.engines:
        res = {}
        for bank in banks:
            reports, seconds, thr, plan, all_tracks = run_chain(records, chain_config(engine, bank, a.max_rate, combine=a.combine), with_tracks=True)
            res["on" if bank else "off"] = {"targets": per_target(reports, thr, truths), "all_tracks": all_tracks, "seconds": seconds,
                                             "seconds_median_after_first": float(np.median(seconds[1:])) if len(seconds) > 1 else seconds[0],
                                             "detections_per_ping": [len(r["detections"]) for r in reports],
                                             "threshold_db": thr[-1], "bank": plan}
            say(f"{a.scene} {engine} bank {'on ' if bank else 'off'}: {np.median(seconds[1:]) if len(seconds) > 1 else seconds[0]:.2f} s a ping, "
                f"threshold {thr[-1]:.2f} dB, detections a ping {[len(r['detections']) for r in reports]}")
        if a.off_only:
            res["summary"] = {label: off_summary(res["off"]["targets"][label]) for label in truths}
            for label, s in sorted(res["summary"].items(), key=lambda kv: kv[1]["margin_off_db"] if kv[1]["margin_off_db"] is not None else -1e9):
                say(f"  {label:14s} {engine}: margin {s['margin_off_db'] if s['margin_off_db'] is None else round(s['margin_off_db'], 2)} dB (bank not run); "
                    f"detected {s['detected_off']} of {len(records)}; tracked {s['tracked_off']} ({s['kind_off']})")
            result["engines"][engine] = res
            continue
        res["summary"] = {label: summary(res["off"]["targets"][label], res["on"]["targets"][label]) for label in truths}
        for label, s in sorted(res["summary"].items(), key=lambda kv: kv[1].get("net_db", -1e9)):
            if s["pings_both"]:
                say(f"  {label:14s} {engine}: margin {s['margin_off_db']:6.2f} -> {s['margin_on_db']:6.2f} dB (gross {s['gross_db']:+.2f}, net {s['net_db']:+.2f}); "
                    f"detected {s['detected_off']} -> {s['detected_on']} of {len(records)}; tracked {s['tracked_off']} ({s['kind_off']}) -> "
                    f"{s['tracked_on']} ({s['kind_on']}); range rate {np.round(s['range_rate_on'], 3).tolist()} (true {np.round(s['true_range_rate'], 2).tolist()})")
            else:
                say(f"  {label:14s} {engine}: not detected on any ping by both (off {res['off']['targets'][label]['detected']}, on {res['on']['targets'][label]['detected']})")
        result["engines"][engine] = res
    if a.background > 0:
        bcfg = copy.deepcopy(cfg)
        bcfg["scene"] = []
        bcfg["pings"] = dict(bcfg.get("pings", {}), count=int(a.background))
        bcfg["seed"] = int(cfg.get("seed", 0)) + 1000
        if sim is not None:
            back = sim(bcfg, "background")         # the --set marker (and so the cache name) comes along with the copy
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                back = run_scenario(bcfg).records
        if CHAIN_BUILD:
            back = with_navigation(back)
        for budget in (None, 3.0):
            row = {}
            for bank in banks:
                reports, _, _, _ = run_chain(back, chain_config("cpp", bank, a.max_rate, budget, a.combine))
                row["on" if bank else "off"] = sum(len(r["detections"]) for r in reports)
            result["background"]["default" if budget is None else str(budget)] = dict(row, pings=len(back))
            say(f"{a.scene} background, {len(back)} pings, budget {'default' if budget is None else budget}: false detections off {row['off']}, on {row.get('on')}")
    if a.json:
        Path(a.json).write_text(json.dumps(result, indent=1, default=float) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
