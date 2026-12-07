#!/usr/bin/env python3
"""Fortran Bellhop, bellhopcxx and bellhopcuda side by side on the suite's own Bellhop runs (sonar-249n).

    tools/bellhop_programs.py capture SCENE... --out DIR [--pings 1] [--sim-backend host|cuda] [--scene-limit 900]
    tools/bellhop_programs.py compare DIR --program cxx=PATH --program cxx1=PATH,-1 --program cuda=PATH [--json FILE] [--max-cases N]
    tools/bellhop_programs.py repeat DIR --program cxx=PATH [--times 3] [--max-cases N] [--json FILE]
    tools/bellhop_programs.py results SCENE... --program fortran=PATH --program cxx=PATH ... [--pings 6] [--json FILE]
                                      [--sim-backend host|cuda] [--backend host|cuda|auto]

What each step measures (ours):
- `capture` simulates each scene (its own seed and settings; --pings pings, default 1) with the Bellhop program
  GPUSONAR_BELLHOP names (the Fortran one), and keeps every Bellhop run the simulator makes: the input files
  (`run.env` and any `.ssp`, `.bty`, `.brc`), the arrivals file the program wrote (`fortran.arr`) and its seconds,
  under DIR/SCENE/NNN/. Nothing of the programs is kept, only inputs we wrote and their outputs.
- `compare` runs each named program on every captured run, as the simulator would (sim/bellhop.py
  `_invoke_bellhop_2d`), and compares its arrivals with Fortran's, receiver by receiver (`compare_arrivals`): the
  arrival counts; the incoherent energy sum |A|^2 and the coherent pressure at the run's frequency (dB); and, after
  joining the two steps of a pair as Bellhop does (`clusters`: multi-threaded bellhopcxx does not join them), eigenray
  by eigenray, paired with the one of the same surface and bottom bounce counts nearest in delay, the delay, amplitude
  (dB) and launch / arrival angle differences, over the eigenrays within 30 dB of the receiver's strongest. It also records each program's seconds on each run. Worst first in the summary.
- `repeat` runs one program --times times on each captured run, and once more single-threaded (`-1`, the flag of
  bellhopcxx / bellhopcuda's command line, which also switches its arrival merging on: src/mode/arr.hpp merges arrivals
  only when it runs on one thread), and says whether the arrivals files are byte-identical run to run and across thread counts, and if not how far
  apart (the same comparison).
- `results` simulates each scene once per program (GPUSONAR_BELLHOP set to it, and GPUSONAR_BHC_ARGS to its
  arguments, e.g. cxxm=PATH,-mem=1GB, or to the empty string for none: multi-threaded; the same seed) and runs the pings
  through the deployment chain (`LiveChain`, C++ engine, the evaluation tools' defaults: tools/doppler_tone_eval.py
  without the Doppler path); per program: detections a ping, and per target its detections, SNR a ping, track and class
  (tools/doppler_tone_eval.py `per_target`), and the seconds inside the Bellhop program, the simulation and the chain a
  ping. The differences against the first program named, worst first.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))

INPUT_SUFFIXES = (".env", ".ssp", ".bty", ".ati", ".brc", ".trc", ".sbp")
WITHIN_DB = 30.0           # arrivals compared one by one: those within this of the receiver's strongest


def say(text: str) -> None:
    print(text, flush=True)


# --- capture ----------------------------------------------------------------------------------------------------------

class _SceneLimit(Exception):
    pass


def capture(scenes, out: str, pings: int, sim_backend: str, limit_s: float = 900.0) -> dict:
    """Simulate each scene with the configured Bellhop and keep every 2-D Bellhop run's inputs and arrivals. A scene
    still simulating after `limit_s` is stopped (its runs so far are kept; the summary says so)."""
    import signal
    from gpusonar.sim import bellhop
    import doppler_tone_eval as tone_eval
    from gpusonar.config import load_scenario_config
    real = bellhop._invoke_bellhop_2d
    state = {"dir": None, "n": 0}
    summary = {}

    def keeping(exe, tmp, timeout):
        t0 = time.perf_counter()
        proc = real(exe, tmp, timeout)
        seconds = time.perf_counter() - t0
        case = Path(state["dir"]) / f"{state['n']:03d}"
        state["n"] += 1
        case.mkdir(parents=True, exist_ok=True)
        for f in os.listdir(tmp):
            if f.endswith(INPUT_SUFFIXES):
                shutil.copy(os.path.join(tmp, f), case / f)
        arr = os.path.join(tmp, "run.arr")
        if os.path.exists(arr):
            shutil.copy(arr, case / "fortran.arr")
        (case / "meta.json").write_text(json.dumps({"program": exe, "seconds": seconds, "returncode": proc.returncode}))
        return proc

    bellhop._invoke_bellhop_2d = keeping
    try:
        for scene in scenes:
            state["dir"], state["n"] = os.path.join(out, scene), 0
            cfg = load_scenario_config(scene, expand=False)
            if cfg.get("fidelity") == "eigenray":
                cfg["propagation"] = dict(cfg.get("propagation") or {}, paths="bellhop")
            cfg["pings"] = dict(cfg.get("pings", {}), count=int(pings))
            tone_eval.CACHE, tone_eval.SIM_BACKEND = None, sim_backend
            t0 = time.perf_counter()

            def stop(signum, frame):
                raise _SceneLimit()
            old_handler = signal.signal(signal.SIGALRM, stop)
            signal.alarm(int(limit_s))
            try:
                tone_eval.simulate(cfg)
                status = "ok"
            except _SceneLimit:
                status = f"stopped at the limit of {limit_s:.0f} s (the runs before it are kept)"
            except Exception as exc:                     # a scene that cannot run here is reported, not hidden
                status = f"failed: {type(exc).__name__}: {str(exc)[:300]}"
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)
            summary[scene] = {"runs": state["n"], "seconds": round(time.perf_counter() - t0, 1), "status": status}
            say(f"capture {scene}: {state['n']} Bellhop runs, {summary[scene]['seconds']} s, {status}")
    finally:
        bellhop._invoke_bellhop_2d = real
    return summary


def cases(directory: str) -> list:
    return sorted(str(Path(p).parent) for p in glob.glob(os.path.join(directory, "*", "*", "fortran.arr")))


# --- running a program on a captured run --------------------------------------------------------------------------------

def run_case(exe: str, case: str, extra=None, timeout: float = 3600.0):
    """(arrivals path in a fresh temporary copy, seconds, the temporary directory to remove).

    `extra` None and no arguments in `exe` (NAME=PATH,ARG...): the program as the simulator runs it
    (sim/bellhop.py `_invoke_bellhop_2d`: bellhopcxx with `-1 -mem=1GB` unless GPUSONAR_BHC_ARGS, sonar-vuey). Otherwise
    exactly those arguments, before `-2` (an empty tuple: none, the program's own multi-threaded default)."""
    from gpusonar.sim import bellhop
    tmp = tempfile.mkdtemp(prefix="bhprog_")
    for f in os.listdir(case):
        if f.endswith(INPUT_SUFFIXES):
            shutil.copy(os.path.join(case, f), os.path.join(tmp, f))
    exe, own = _split(exe)
    t0 = time.perf_counter()
    if extra is None and not own:
        proc = bellhop._invoke_bellhop_2d(exe, tmp, timeout)
    else:
        args = tuple(own) + tuple(extra or ())
        proc = subprocess.run([exe, *args, "-2", "run"], cwd=tmp, capture_output=True, text=True, timeout=timeout)
    seconds = time.perf_counter() - t0
    arr = os.path.join(tmp, "run.arr")
    if proc.returncode != 0 or not os.path.exists(arr) or os.path.getsize(arr) == 0:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError(f"{exe} failed on {case} (exit {proc.returncode}): {proc.stdout[-300:]} {proc.stderr[-300:]}")
    return arr, seconds, tmp


# --- the comparison ---------------------------------------------------------------------------------------------------

def _db(x):
    return 10.0 * np.log10(np.maximum(x, 1e-300))


def clusters(a, t, ns, nb, launch, arrive, window: float):
    """One receiver's arrivals joined as Bellhop joins the two steps of a pair (src/arrivals.hpp IsSecondStepOfPair in
    bellhopcxx, ArrMod.f90 AddArr in Fortran): within one (surface, bottom) bounce family, arrivals whose delays lie
    within `window` (0.05 / omega, their phase tolerance) of the previous one form one, with the summed magnitude, the
    magnitude-weighted delay and angles, and the phase of the strongest. bellhopcxx run on more than one thread does not
    join them (src/mode/arr.hpp: AllowMerging only with one thread), so its arrivals are compared after this."""
    out = {k: [] for k in ("a", "t", "ns", "nb", "launch", "arrive", "n")}
    if len(a) == 0:
        return {k: np.array(v) for k, v in out.items()}
    for fam in sorted(set(zip(ns.tolist(), nb.tolist()))):
        idx = np.flatnonzero((ns == fam[0]) & (nb == fam[1]))
        idx = idx[np.argsort(t[idx], kind="stable")]
        groups, cur = [], [idx[0]]
        for k in idx[1:]:
            if t[k] - t[cur[-1]] < window:
                cur.append(k)
            else:
                groups.append(cur)
                cur = [k]
        groups.append(cur)
        for g in groups:
            g = np.array(g)
            mag = np.abs(a[g])
            w = mag / mag.sum() if mag.sum() > 0 else np.full(len(g), 1.0 / len(g))
            out["a"].append(mag.sum() * np.exp(1j * np.angle(a[g][np.argmax(mag)])))
            out["t"].append(float(np.sum(w * t[g])))
            out["launch"].append(float(np.sum(w * launch[g])))
            out["arrive"].append(float(np.sum(w * arrive[g])))
            out["ns"].append(fam[0])
            out["nb"].append(fam[1])
            out["n"].append(len(g))
    return {k: np.array(v) for k, v in out.items()}


def compare_arrivals(ref, other, within_db: float = WITHIN_DB) -> dict:
    """Receiver-by-receiver differences of `other` against `ref` (both sim.bellhop.Arrivals on the same grid).

    As written: count_* (arrival counts), energy_db (|10 log10 sum |A|^2| difference over receivers where the reference
    has energy; quantiles over receivers p50, p99, max) and pressure_db (the same for the coherent
    |sum A exp(-i 2 pi f tau)|^2, the field at the run's frequency). After joining the steps of a pair (`clusters`, on
    both sides): eigenrays_* (their counts), joined_energy_db (as energy_db, of the joined arrivals), and eigenray by
    eigenray, for those within `within_db` of the receiver's strongest (reference), paired with the eigenray of the same
    bounce counts nearest in delay: delay_s, amp_db, launch_deg, arrive_deg; unpaired: those with no such eigenray, and
    their largest share of a receiver's energy (unpaired_energy_db_max, dB)."""
    if ref.amplitude and (np.shape(ref.depths) != np.shape(other.depths) or np.shape(ref.ranges) != np.shape(other.ranges)):
        raise ValueError("the two arrival sets are not on the same grid")
    f = ref.frequency
    window = 0.05 / (2.0 * np.pi * f)
    counts_ref, counts_oth, eig_ref, eig_oth = [], [], [], []
    e_diff, p_diff, j_diff = [], [], []
    d_delay, d_amp, d_launch, d_arrive = [], [], [], []
    unpaired, unpaired_share, paired_n = 0, [], 0
    for i in range(len(ref.depths)):
        for j in range(len(ref.ranges)):
            a0, t0 = ref.amplitude[i][j], ref.delay[i][j]
            a1, t1 = other.amplitude[i][j], other.delay[i][j]
            counts_ref.append(len(a0))
            counts_oth.append(len(a1))
            c0 = clusters(a0, t0, ref.n_surface[i][j], ref.n_bottom[i][j], ref.launch_angle[i][j], ref.arrival_angle[i][j], window)
            c1 = clusters(a1, t1, other.n_surface[i][j], other.n_bottom[i][j], other.launch_angle[i][j], other.arrival_angle[i][j], window)
            eig_ref.append(len(c0["a"]))
            eig_oth.append(len(c1["a"]))
            e0, e1 = float(np.sum(np.abs(a0) ** 2)), float(np.sum(np.abs(a1) ** 2))
            if e0 <= 0.0:
                continue
            e_diff.append(abs(_db(e1) - _db(e0)))
            j0, j1 = float(np.sum(np.abs(c0["a"]) ** 2)), float(np.sum(np.abs(c1["a"]) ** 2))
            j_diff.append(abs(_db(j1) - _db(j0)))
            p0 = abs(np.sum(a0 * np.exp(-2j * np.pi * f * t0))) ** 2
            p1 = abs(np.sum(a1 * np.exp(-2j * np.pi * f * t1))) ** 2
            if p0 > 0.0:
                p_diff.append(abs(_db(p1) - _db(p0)))
            strongest = float(np.max(np.abs(c0["a"]) ** 2))
            keep = np.abs(c0["a"]) ** 2 >= strongest * 10.0 ** (-within_db / 10.0)
            lost = 0.0
            for k in np.flatnonzero(keep):
                same = np.flatnonzero((c1["ns"] == c0["ns"][k]) & (c1["nb"] == c0["nb"][k]))
                if len(same) == 0:
                    unpaired += 1
                    lost += abs(c0["a"][k]) ** 2
                    continue
                m = same[np.argmin(np.abs(c1["t"][same] - c0["t"][k]))]
                paired_n += 1
                d_delay.append(abs(c1["t"][m] - c0["t"][k]))
                d_amp.append(abs(_db(abs(c1["a"][m]) ** 2) - _db(abs(c0["a"][k]) ** 2)))
                d_launch.append(abs(np.degrees(c1["launch"][m] - c0["launch"][k])))
                d_arrive.append(abs(np.degrees(c1["arrive"][m] - c0["arrive"][k])))
            if lost > 0.0:
                unpaired_share.append(_db(lost / j0))
    counts_ref, counts_oth = np.array(counts_ref), np.array(counts_oth)

    def q(x):
        x = np.asarray(x, dtype=float)
        if x.size == 0:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
        return {"p50": float(np.percentile(x, 50)), "p95": float(np.percentile(x, 95)), "p99": float(np.percentile(x, 99)),
                "max": float(x.max())}

    return {
        "receivers": int(counts_ref.size),
        "arrivals_ref": int(counts_ref.sum()), "arrivals_other": int(counts_oth.sum()),
        "receivers_count_differs": int(np.sum(counts_ref != counts_oth)),
        "count_diff_max": int(np.max(np.abs(counts_oth - counts_ref))) if counts_ref.size else 0,
        "eigenrays_ref": int(np.sum(eig_ref)), "eigenrays_other": int(np.sum(eig_oth)),
        "energy_db": q(e_diff), "joined_energy_db": q(j_diff), "pressure_db": q(p_diff),
        "paired": paired_n, "unpaired": unpaired,
        "unpaired_energy_db_max": float(max(unpaired_share)) if unpaired_share else None,
        "delay_s": q(d_delay), "amp_db": q(d_amp), "launch_deg": q(d_launch), "arrive_deg": q(d_arrive),
    }


def compare(directory: str, programs: dict, max_cases: int | None = None, json_path: str | None = None) -> dict:
    from gpusonar.sim.bellhop import read_arrivals
    rows = []
    for case in select(directory, max_cases):
        meta = json.loads((Path(case) / "meta.json").read_text())
        ref = read_arrivals(os.path.join(case, "fortran.arr"))
        row = {"scene": Path(case).parent.name, "case": Path(case).name, "fortran_s": meta["seconds"], "programs": {}}
        for name, exe in programs.items():
            try:
                arr, seconds, tmp = run_case(exe, case)
                try:
                    row["programs"][name] = dict(compare_arrivals(ref, read_arrivals(arr)), seconds=seconds)
                finally:
                    shutil.rmtree(tmp, ignore_errors=True)
            except Exception as exc:
                row["programs"][name] = {"error": f"{type(exc).__name__}: {str(exc)[:400]}"}
        rows.append(row)
        say(f"{row['scene']}/{row['case']}: fortran {meta['seconds']:.2f} s; " + "; ".join(
            f"{n} " + (p["error"][:120] if "error" in p else
                       f"{p['seconds']:.2f} s, arrivals {p['arrivals_ref']}->{p['arrivals_other']}, eigenrays {p['eigenrays_ref']}->{p['eigenrays_other']}, "
                       f"joined energy p99 {p['joined_energy_db']['p99']:.3f} dB, energy max {p['energy_db']['max']:.3f} dB "
                       f"p99 {p['energy_db']['p99']:.3f}, pressure p99 {p['pressure_db']['p99']:.2f} dB, delay max {p['delay_s']['max']:.2e} s, "
                       f"amp p99 {p['amp_db']['p99']:.3f} dB, unpaired {p['unpaired']}")
            for n, p in row["programs"].items()))
        if json_path:                     # what was measured so far survives a time limit
            Path(json_path).write_text(json.dumps({"cases": rows, "summary": summarise(rows, list(programs))}, default=float) + "\n")
    return {"cases": rows, "summary": summarise(rows, list(programs))}


def summarise(rows, names) -> dict:
    """Per program and scene: the worst of each measure over the scene's runs, and the seconds in total."""
    out = {}
    for name in names:
        per = {}
        for r in rows:
            p = r["programs"].get(name, {})
            s = per.setdefault(r["scene"], {"runs": 0, "errors": 0, "fortran_s": 0.0, "seconds": 0.0, "arrivals_ref": 0,
                                            "arrivals_other": 0, "receivers": 0, "receivers_count_differs": 0, "energy_db_max": 0.0,
                                            "energy_db_p99": 0.0, "joined_energy_db_p99": 0.0, "eigenrays_ref": 0, "eigenrays_other": 0,
                                            "pressure_db_p99": 0.0, "delay_s_max": 0.0, "amp_db_p99": 0.0,
                                            "launch_deg_max": 0.0, "unpaired": 0, "unpaired_energy_db_max": None})
            s["runs"] += 1
            s["fortran_s"] += r["fortran_s"]
            if "error" in p:
                s["errors"] += 1
                s["error"] = p["error"]
                continue
            s["seconds"] += p["seconds"]
            for k in ("arrivals_ref", "arrivals_other", "eigenrays_ref", "eigenrays_other", "receivers", "receivers_count_differs", "unpaired"):
                s[k] += p[k]
            s["energy_db_max"] = max(s["energy_db_max"], p["energy_db"]["max"])
            s["energy_db_p99"] = max(s["energy_db_p99"], p["energy_db"]["p99"])
            s["joined_energy_db_p99"] = max(s["joined_energy_db_p99"], p["joined_energy_db"]["p99"])
            s["pressure_db_p99"] = max(s["pressure_db_p99"], p["pressure_db"]["p99"])
            s["delay_s_max"] = max(s["delay_s_max"], p["delay_s"]["max"])
            s["amp_db_p99"] = max(s["amp_db_p99"], p["amp_db"]["p99"])
            s["launch_deg_max"] = max(s["launch_deg_max"], p["launch_deg"]["max"])
            if p["unpaired_energy_db_max"] is not None:
                s["unpaired_energy_db_max"] = max(s["unpaired_energy_db_max"] or -999.0, p["unpaired_energy_db_max"])
        out[name] = dict(sorted(per.items(), key=lambda kv: -kv[1]["pressure_db_p99"]))
    return out


def select(directory: str, max_cases: int | None) -> list:
    """The captured runs; with max_cases, the first max_cases of each scene."""
    found = cases(directory)
    if not max_cases:
        return found
    by_scene = {}
    for c in found:
        by_scene.setdefault(Path(c).parent.name, []).append(c)
    return [c for v in by_scene.values() for c in v[:max_cases]]


def repeat(directory: str, exe: str, times: int, max_cases: int | None = None) -> dict:
    """Byte identity run to run and against a single-threaded run (`-1`), per captured run."""
    from gpusonar.sim.bellhop import read_arrivals
    rows = []
    for case in select(directory, max_cases):
        files, tmps = [], []
        try:
            for _ in range(times):
                arr, _, tmp = run_case(exe, case, extra=())        # multi-threaded: the program's own default
                files.append(Path(arr).read_bytes())
                tmps.append(tmp)
            singles = []
            for _ in range(2):
                single, _, tmp = run_case(exe, case, extra=("-1",))
                tmps.append(tmp)
                singles.append(Path(single).read_bytes())
            one = singles[0]
            row = {"scene": Path(case).parent.name, "case": Path(case).name,
                   "run_to_run_identical": all(f == files[0] for f in files[1:]),
                   "single_thread_run_to_run_identical": singles[0] == singles[1],
                   "single_thread_identical": one == files[0]}
            if not row["run_to_run_identical"]:
                a = [read_arrivals(os.path.join(t, "run.arr")) for t in tmps[:2]]
                row["run_to_run"] = compare_arrivals(a[0], a[1])
            if not row["single_thread_identical"]:
                row["single_vs_multi"] = compare_arrivals(read_arrivals(os.path.join(tmps[-1], "run.arr")),
                                                          read_arrivals(os.path.join(tmps[0], "run.arr")))
        finally:
            for t in tmps:
                shutil.rmtree(t, ignore_errors=True)
        rows.append(row)
        say(f"repeat {row['scene']}/{row['case']}: run to run identical {row['run_to_run_identical']}, "
            f"single thread run to run {row['single_thread_run_to_run_identical']}, single vs multi identical {row['single_thread_identical']}"
            + (f"; multi vs single energy max {row['single_vs_multi']['energy_db']['max']:.3g} dB, arrivals "
               f"{row['single_vs_multi']['arrivals_ref']}->{row['single_vs_multi']['arrivals_other']}" if "single_vs_multi" in row else ""))
    return {"program": exe, "times": times, "cases": rows}


# --- results through the chain --------------------------------------------------------------------------------------

def results(scenes, programs: dict, pings: int | None, sim_backend: str, backend: str) -> dict:
    import warnings
    import doppler_tone_eval as tone_eval
    from doppler_bank_eval import truth
    from gpusonar.config import load_scenario_config
    real_run = subprocess.run
    acc = {}

    def timed(*a, **k):
        t = time.perf_counter()
        try:
            return real_run(*a, **k)
        finally:
            cmd = a[0] if a else k.get("args")
            name = os.path.basename(cmd[0] if isinstance(cmd, (list, tuple)) else str(cmd).split()[0])
            e = acc.setdefault(name, [0.0, 0])
            e[0] += time.perf_counter() - t
            e[1] += 1

    out = {}
    subprocess.run = timed
    try:
        for scene in scenes:
            out[scene] = {}
            for name, exe in programs.items():
                cfg = load_scenario_config(scene, expand=False)
                if cfg.get("fidelity") == "eigenray":
                    cfg["propagation"] = dict(cfg.get("propagation") or {}, paths="bellhop")
                if pings:
                    cfg["pings"] = dict(cfg.get("pings", {}), count=int(pings))
                path, args = _split(exe)
                os.environ["GPUSONAR_BELLHOP"] = path
                # NAME=PATH with no arguments: none at all, the program's own (multi-threaded) default, as measured in
                # D-331; not the simulator's bellhopcxx default `-1 -mem=1GB` of sonar-vuey (name that as NAME=PATH,-1,-mem=1GB).
                os.environ["GPUSONAR_BHC_ARGS"] = " ".join(args)
                tone_eval.CACHE, tone_eval.SIM_BACKEND, tone_eval.BACKEND = None, sim_backend, backend
                acc.clear()
                t0 = time.perf_counter()
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        records = tone_eval.simulate(cfg)
                except Exception as exc:
                    out[scene][name] = {"error": f"{type(exc).__name__}: {str(exc)[:400]}"}
                    say(f"results {scene} {name}: {out[scene][name]['error']}")
                    continue
                sim_s = time.perf_counter() - t0
                program_s = {k: {"s": round(v[0], 2), "calls": v[1]} for k, v in acc.items()}
                c = float(records[0].environment.sound_speed)
                truths = truth(cfg, len(records), None)
                reports, seconds, stages = tone_eval.run_chain(records, tone_eval.chain_config("cpp", None, 3.0))
                targets = tone_eval.per_target(reports, stages, truths, 0.25 * c * float(records[0].transmit.waveform.duration))
                for t in targets.values():
                    for p in t["pings"]:
                        p.pop("tone", None)
                out[scene][name] = {
                    "program": exe, "pings": len(records), "simulation_s": round(sim_s, 2), "program_s": program_s,
                    "chain_s_per_ping_after_first": float(np.median(seconds[1:])) if len(seconds) > 1 else float(seconds[0]),
                    "detections_per_ping": [len(r["detections"]) for r in reports],
                    "tracks_last_ping": len(reports[-1]["tracks"]),
                    "track_kinds_last_ping": sorted(str(t.get("kind")) for t in reports[-1]["tracks"]),
                    "targets": targets}
                say(f"results {scene} {name}: sim {sim_s:.1f} s (programs {program_s}), detections a ping "
                    f"{out[scene][name]['detections_per_ping']}, tracks {out[scene][name]['tracks_last_ping']}; " + "; ".join(
                        f"{lab} det {t['detected']}/{len(t['pings'])} snr {[None if p['snr_db'] is None else round(p['snr_db'], 2) for p in t['pings']]} "
                        f"tracked {t['tracked']} ({t['kind']})" for lab, t in targets.items()))
    finally:
        subprocess.run = real_run
    out["_differences"] = result_differences(out, list(programs))
    return out


def result_differences(out: dict, names) -> list:
    """Per scene and program (against the first named): worst first by the largest target SNR difference."""
    rows = []
    base = names[0]
    for scene, res in out.items():
        if scene.startswith("_") or base not in res or "error" in res[base]:
            continue
        b = res[base]
        for name in names[1:]:
            o = res.get(name)
            if not o or "error" in o:
                rows.append({"scene": scene, "program": name, "error": (o or {}).get("error", "not run")})
                continue
            snr, det, cls = 0.0, 0, []
            for lab, tb in b["targets"].items():
                to = o["targets"].get(lab)
                if to is None:
                    continue
                det += abs(to["detected"] - tb["detected"])
                for pb, po in zip(tb["pings"], to["pings"]):
                    if pb["snr_db"] is not None and po["snr_db"] is not None:
                        snr = max(snr, abs(po["snr_db"] - pb["snr_db"]))
                    elif (pb["snr_db"] is None) != (po["snr_db"] is None):
                        snr = max(snr, float("inf"))
                if tb["kinds"] != to["kinds"] or tb["tracked"] != to["tracked"]:
                    cls.append(lab)
            rows.append({"scene": scene, "program": name, "target_snr_db_max_diff": snr, "target_detections_diff": det,
                         "detections_per_ping": [b["detections_per_ping"], o["detections_per_ping"]],
                         "tracks_last_ping": [b["tracks_last_ping"], o["tracks_last_ping"]],
                         "class_or_track_differs": cls,
                         "program_s": [sum(v["s"] for k, v in b["program_s"].items() if "bellhop" in k.lower()),
                                       sum(v["s"] for k, v in o["program_s"].items() if "bellhop" in k.lower())],
                         "simulation_s": [b["simulation_s"], o["simulation_s"]]})
    return sorted(rows, key=lambda r: -(r.get("target_snr_db_max_diff") or 0.0) if "error" not in r else -1e9)


def _programs(items) -> dict:
    """NAME=PATH or NAME=PATH,ARG,... (arguments before the dimension flag, e.g. cxx1=PATH,-1: bellhopcxx on one thread)."""
    out = {}
    for item in items or []:
        name, sep, path = item.partition("=")
        if not sep:
            raise SystemExit(f"--program {item!r}: NAME=PATH[,ARG...]")
        out[name] = path
    return out


def _split(spec: str):
    """(program path, its extra arguments) of a NAME=PATH[,ARG...] value."""
    path, *args = spec.split(",")
    return path, tuple(args)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("scenes", nargs="+")
    c.add_argument("--out", required=True)
    c.add_argument("--pings", type=int, default=1)
    c.add_argument("--sim-backend", default="host", choices=["host", "cuda"])
    c.add_argument("--scene-limit", type=float, default=900.0, help="seconds a scene may simulate before it is stopped")
    c.add_argument("--json")
    m = sub.add_parser("compare")
    m.add_argument("dir")
    m.add_argument("--program", action="append", required=True, metavar="NAME=PATH")
    m.add_argument("--max-cases", type=int)
    m.add_argument("--json")
    r = sub.add_parser("repeat")
    r.add_argument("dir")
    r.add_argument("--program", required=True, metavar="NAME=PATH")
    r.add_argument("--times", type=int, default=3)
    r.add_argument("--max-cases", type=int)
    r.add_argument("--json")
    s = sub.add_parser("results")
    s.add_argument("scenes", nargs="+")
    s.add_argument("--program", action="append", required=True, metavar="NAME=PATH")
    s.add_argument("--pings", type=int)
    s.add_argument("--sim-backend", default="host", choices=["host", "cuda"])
    s.add_argument("--backend", default="host", choices=["host", "cuda", "auto"])
    s.add_argument("--json")
    a = ap.parse_args(argv)
    if a.cmd == "capture":
        res = capture(a.scenes, a.out, a.pings, a.sim_backend, a.scene_limit)
    elif a.cmd == "compare":
        res = compare(a.dir, _programs(a.program), a.max_cases, a.json)
    elif a.cmd == "repeat":
        res = repeat(a.dir, list(_programs([a.program]).values())[0], a.times, a.max_cases)
    else:
        res = results(a.scenes, _programs(a.program), a.pings, a.sim_backend, a.backend)
    text = json.dumps(res, indent=1, default=float)
    if a.json:
        Path(a.json).write_text(text + "\n")
    if a.cmd == "compare":
        say(json.dumps(res["summary"], indent=1, default=float))
    if a.cmd == "results":
        say(json.dumps(res["_differences"], indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
