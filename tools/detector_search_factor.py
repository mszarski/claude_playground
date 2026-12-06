#!/usr/bin/env python3
"""Count the multiscale detector's false detections on noise-only pings: where its measured constants come from.

    tools/detector_search_factor.py [--pings 400] [--rows 1,2,3] [--budgets 3,1,0.3,0.1] [--seed 4000] [--json FILE]
    tools/detector_search_factor.py --verify [--pings 200] [--budgets 3,1] [--seed 9000] [--json FILE]
    tools/detector_search_factor.py --search-factor 2.5 ...       the detector as it was: one flat factor for every test
    tools/detector_search_factor.py --at-default [--maps long_range,flank,static] [--rows 1,2,3] [--pings 100000]
                                    [--backend auto] [--workers 4] [--max-seconds S] [--seed 20000] [--json FILE]
    tools/detector_search_factor.py --replay AT_DEFAULT.json [--seed 20000] [--json FILE]
    tools/detector_search_factor.py --at-default --scene SCENE --builds BUILD[,BUILD] [--set KEY=VALUE ...] [--pings 3000]
                                    [--batch 20] [--backend auto] [--max-seconds S] [--seed 30000] [--json FILE]

The detector (libs/live detector.hpp) turns a budget of false detections per ping into a threshold for each of its
tests by counting the independent tests its map holds. The map is sampled finer than a range resolution and a
beamwidth, its largest sample is searched for, and a detection is a group of flagged cells, so that count cannot be
read off the grid. It is

    the single sample    kSearchSample[rows] x beams x extent / resolution x u
    the cell mean        kSearchMean[rows]   x beams x extent / cell       x sqrt(u) x hazard

with u = rows x looks x threshold (how the number of separate maxima of a smooth field, and of upcrossings along
bearing, grows with the threshold: docs/PHYSICS_NOTES.md Sec. 29.3), and the two constants per number of rows MEASURED
here.

What is done: noise-only pings of the long-range array with one, two and three rows (configs/sonars
popoto_long_range, _2row, _3row; 800 m of window, the deployed bearings -60 to 60 degrees every 0.5, white noise on
every hydrophone) go through the Python chain's own map; on each map the detector is run with ONE of its tests at a
time, at the threshold its plan gives for a stated number of false detections per ping from that test, and the
detections it reports are counted. The constant that would have made the count equal what was asked is the plan's own
times found / asked; it is printed per budget and pooled over the budgets of 3 a ping and fewer (at 10 a ping
neighbouring false detections begin to be merged), with the count and its Poisson error.

`--verify`: the whole detector as shipped (both tests, the constants in the code) at loosened budgets on other seeds:
false detections per ping against the budget.

The table in libs/live/include/sonar/live/detector.hpp was made with the default arguments, starting from a flat factor
of 2.5 (`--search-factor 2.5`, growth laws applied to the thresholds used); run it again and compare before changing
the map (bearing step, samples per cell, aperture window) or the grouping.

At the default budget (one false detection in a thousand pings) the count is `--at-default` below: measured on an L4 in
2026-11 (issue sonar-ydi; HF jobs 6b03d2718d268c0fbd23ad8d, 6b03efcc130a00b5aa8290a6, 6b04188d7a38dcb7ff6e8e25), the whole
detector gave 0.79, 0.90, 0.80 of the budget for one, two, three rows of the long-range array (100 000, 100 000, 89 594
pings), 0.76 on the flank array (100 000), 1.01 and 0.73 on the static two- and three-row arrays (41 553, 40 000). The
95 % intervals of the two one-row counts (0.63 to 0.98, 0.60 to 0.95) lie just under the budget, the others hold it; the
constants were kept (under the budget is the safe side, and the threshold it costs is under 0.1 dB). Split between the
tests (`--replay`), the single sample ran 0.64 to 0.70 of its share (pooled 0.67, 0.57 to 0.79) and the cell mean 0.90 to
1.35 (two rows pooled 1.26, 1.01 to 1.55).

`--at-default` is that count (issue sonar-ydi): the whole detector as shipped, through the C++ chain (engine cpp, the map
and the detector's statistic on the GPU with --backend cuda), at the default budget, on a hundred thousand noise-only
pings of each map and row count (DEFAULT_MAPS: D-134's map and a second one), with an exact 95 % Poisson interval for
false detections a ping over the budget. tools/gpu_job.sh runs it on a GPU (GPUSONAR_JOB=falsealarm).

How `--at-default` differs from a deployed long-range build (issue sonar-esy9, the audit of 2026-12-03), said plainly: its
pings are white Gaussian noise on every hydrophone (no ambient-noise spectrum, no surface or bubble reverberation, no sea
state); its window is 0.8 km at 0.9 to 1.7 km; its chain is the defaults with bearings -60 to 60 degrees and `elevation: {}`,
WITHOUT the build's `cfar` (the hull scale `hull_span_m: 100.0` that every long-range build deploys, a third test of the
detector), its `elevation` settings or its profile; and it counts below the chain's 9 dB floor too (`min_snr_db: 0`). It
measures the detector's constants, not a deployed build at a site.

`--at-default --scene SCENE --builds BUILD,...` (opt-in, sonar-esy9) counts a deployed build at a site instead: the scene's
target-free pings (configs/scenarios/SCENE.yaml with its targets removed, as tools/doppler_bank_eval.py's background;
`--set KEY=VALUE` changes the scene first, e.g. `--set environment.sea_state=3`; the scene's sonar replaced by the build's
generated sonar), simulated `--batch` pings at a time (batch k with seed `--seed` + k, its pings later in time than the
batch before), on `--backend` (the simulator's and the chain's), through the build's DEPLOYED chain (doppler_bank_eval.
build_chain: the deployment file's chain less `sync` and `coverage`; engine cpp) at its own budget (`budget` in the JSON:
the chain's `cfar.false_alarms_per_ping`, 2e-4 a ping on the long-range builds since D-349, with `cfar.noise_model: map`;
1e-3 before). Every detection is a false one. Two counts: the chain as deployed (its 9 dB floor) and the detector's own (the same chain with
`min_snr_db: 0`). Each with the exact 95 % Poisson interval of the rate (Garwood, two-sided) and the one-sided 95 % upper
bound (about 3 / N a ping when none is seen). The budget is per ping of the window the record holds: the scene's window
(1.4 km at the deep 12 km scenes), not the build's deployed window, whose thresholds the plan sets for its own extent. The
JSON is written after every batch; `--max-seconds` stops a build early (said in the result). `--attribute` (opt-in): the
same pings also through the same chain without the hull scale, at both floors (`found_no_hull`, `found_no_hull_floor_0db`).
`--variant NAME=KEY=VALUE[;KEY=VALUE...]` (opt-in, repeatable, sonar-cl0q): the same pings also through the deployed chain
with those chain keys set (e.g. `fix=cfar.noise_model=map`, `nohull_fix=cfar.noise_model=map;cfar.hull_span_m=0.0`,
`b40=bearings_deg=[-40.0,40.0,0.5]`), run at a 0 dB floor and counted at 0 dB and above the variant's own floor; with
`cfar.noise_model: map` the looks each ping measured. The controlled replays of sonar-cl0q change the scene with `--set`
(the same seeds: the same random draws, shaped otherwise): `receiver.ambient_noise.spectrum=flat` (the Wenz shape
removed), `receiver.ambient_noise.coherence=independent` (no coherence between hydrophones), `reverberation=[]`.

The proof of D-349 (the long-range default `noise_model: map` at 2e-4 a ping, the owner 2026-12-04): each `--scene` result
carries `proof` (and each variant its own): the count, the exact 95 % interval, the one-sided 95 % upper bound, and whether
that bound is at or under the chain's budget (`shows_budget_95`) and under POP-3's 1e-3 a ping (`shows_requirement_95`),
or the interval lies wholly above either (`contradicts_*`). The detector before D-349 runs on the same pings as the variant
`before=cfar.noise_model=replica;cfar.false_alarms_per_ping=1.0e-3`. `--pool A.json,B.json [--json FILE]` sums parts run
as separate jobs on disjoint seeds (one job is limited to 3 h) and gives the proof on the sum.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from gpusonar import core, detect, live  # noqa: E402
from gpusonar.live import LiveChain  # noqa: E402
from gpusonar.sim import Scene, make_pose, simulate_ping  # noqa: E402
from gpusonar.sonar import SonarModel  # noqa: E402

SONARS = {1: "popoto_long_range", 2: "popoto_long_range_2row", 3: "popoto_long_range_3row"}
WINDOW = {"receive": {"kind": "baseband", "sample_rate": 8000.0, "window": {"range": [900.0, 1700.0]}}}
CHAIN = {"bearings_deg": [-60.0, 60.0, 0.5], "backend": "host", "cell_statistic": "multiscale"}
NOISE_RMS = 2e-4
POOLED_BUDGETS = 3.0          # budgets up to this many false detections a ping go into the pooled constant
TESTS = ((0, "sample"), (1, "cell mean"))


def say(text: str) -> None:
    print(text, flush=True)


def noise_ping(sonar, seed: int, sequence: int = 0):
    """One ping with nothing in the water: white noise on every hydrophone (the target is 300 dB down)."""
    scene = Scene()
    scene.add_points([[0.0, 1300.0, 0.0]], target_strength_db=-300.0)
    return simulate_ping(sonar, make_pose(position=(0.0, 0.0, 0.0)), scene, noise_rms=NOISE_RMS, rng=np.random.default_rng(seed), sequence=sequence,
                         environment={"sound_speed": 1500.0}, adc=False, absorption_model="none")


def chain_config(rows: int, **cfar) -> dict:
    cfg = dict(CHAIN, engine="python")
    if rows > 1:
        cfg["elevation"] = {}                       # the rows' maps are added in power
    cfar = {k: v for k, v in cfar.items() if v is not None}
    if cfar:
        cfg["cfar"] = cfar
    return cfg


def template(rows: int):
    return SonarModel.load(SONARS[rows], WINDOW).make_record(core.Pose(), environment={"sound_speed": 1500.0})


def maps(rows: int, pings: int, seed: int):
    """The chain's own map of each noise ping, as its detector is handed it: (fine, cell_mean, fine_ranges, cell_ranges,
    bearings, guard, train, plan)."""
    sonar = SonarModel.load(SONARS[rows], WINDOW)
    seen = []
    plain = detect.multiscale

    def spy(*args):
        seen.append(args)
        return plain(*args)

    detect.multiscale = spy
    try:
        with LiveChain(chain_config(rows)) as chain:
            for i in range(pings):
                chain.process(noise_ping(sonar, seed + i, i))
                yield seen.pop()
    finally:
        detect.multiscale = plain


def one_test(plan: dict, which: int) -> dict:
    """The plan with only test `which` (0: the sample, 1: the cell mean) switched on."""
    scales = [dict(s) for s in plan["scales"][:2]]
    scales[1 - which]["factor"] = float("inf")
    return dict(plan, scales=scales)


def growth(scale: dict, rows: int) -> float:
    """What the test's count of tests grows by with its threshold (detector.hpp): u for the sample, sqrt(u) x the
    statistic's hazard for a mean; u = rows x looks x threshold."""
    x, a = float(scale["factor"]), rows * float(scale["looks"])
    u = a * x
    if int(scale["cells"]) == 0:
        return u
    h = 1e-4 * x
    w = list(scale["weights"])
    hazard = (np.log(core.weighted_exponential_tail(w, rows, x - h)) - np.log(core.weighted_exponential_tail(w, rows, x + h))) / (2.0 * h * a)
    return float(np.sqrt(u) * hazard)


def measure(rows_list, pings: int, budgets, seed: int, search_factor=None, log=say, store: Path | None = None) -> dict:
    """Each test alone at each budget. `search_factor`: a flat factor for the thresholds used (None: the code's table)."""
    out = {}
    for rows in rows_list:
        t0 = time.time()
        record = template(rows)
        # A budget of 2 b shared between the two tests: b false detections a ping asked of each.
        plans = {b: live.detector_plan(record, chain_config(rows, false_alarms_per_ping=2.0 * b, search_factor=search_factor), rows) for b in budgets}
        counts = {(w, b): 0 for w, _ in TESTS for b in budgets}
        for args in maps(rows, pings, seed + 100000 * rows):
            for (which, b) in counts:
                counts[(which, b)] += len(detect.multiscale(*args[:-1], one_test(plans[b], which))[0])
        any_plan = plans[budgets[0]]
        res = {"rows": rows, "pings": pings, "seconds": round(time.time() - t0, 1), "beams": any_plan["beams"], "cell_m": any_plan["cell_m"],
               "resolution_m": any_plan["resolution_m"], "samples_per_cell": any_plan["samples_per_cell"], "tests": {}}
        for which, name in TESTS:
            entries, found, expected = [], 0, 0.0
            for b in budgets:
                s = plans[b]["scales"][which]
                n = counts[(which, b)]
                places = any_plan["beams"] * res["cell_m"] * (len(args[3])) / max(s["length_m"], res["resolution_m"])
                grows = growth(s, rows)
                # the constant that would have made the count what was asked, with the growth laws: tests x found / asked / (places x growth)
                constant = s["tests"] * n / (b * pings) / (places * grows)
                entries.append({"asked_per_ping": b, "found": n, "found_per_ping": n / pings, "ratio": n / (b * pings), "ratio_sigma": np.sqrt(max(n, 1)) / (b * pings),
                                "threshold_db": float(10.0 * np.log10(s["factor"])), "plan_tests": s["tests"], "plan_search": s["search"], "growth": grows,
                                "constant": constant})
                if b <= POOLED_BUDGETS:
                    found += n
                    expected += b * pings * places * grows / s["tests"]
                log(f"rows {rows} {name:9s} asked {b:5.2f} a ping at {entries[-1]['threshold_db']:5.2f} dB: found {n:5d} in {pings} pings = {n / pings:.3f} a ping, "
                    f"{n / (b * pings):.2f} +- {np.sqrt(max(n, 1)) / (b * pings):.2f} of what was asked; constant {constant:.3f}")
            pooled = found / expected if expected > 0 else float("nan")
            res["tests"][name] = {"looks": plans[budgets[0]]["scales"][which]["looks"], "by_budget": entries, "constant": pooled,
                                  "constant_sigma": pooled / np.sqrt(max(found, 1)), "detections": found}
            log(f"rows {rows} {name:9s} constant over the budgets of {POOLED_BUDGETS:g} a ping and fewer: {pooled:.3f} +- {pooled / np.sqrt(max(found, 1)):.3f} ({found} detections)")
        out[str(rows)] = res
        if store is not None:
            store.write_text(json.dumps(out, indent=1, default=float) + "\n")       # after every row count: a long run can be read while it goes
    return out


def verify(rows_list, pings: int, budgets, seed: int, search_factor=None, log=say, store: Path | None = None) -> dict:
    """The detector as shipped (both tests) at loosened budgets, counted on the chain's own maps."""
    out = {}
    for rows in rows_list:
        record = template(rows)
        plans = {b: live.detector_plan(record, chain_config(rows, false_alarms_per_ping=b, search_factor=search_factor), rows) for b in budgets}
        counts = {b: 0 for b in budgets}
        for args in maps(rows, pings, seed + 100000 * rows):
            for b in budgets:
                counts[b] += len(detect.multiscale(*args[:-1], plans[b])[0])
        out[str(rows)] = {str(b): {"found": n, "pings": pings, "per_ping": n / pings, "ratio": n / (b * pings), "ratio_sigma": np.sqrt(max(n, 1)) / (b * pings),
                                   "thresholds_db": [float(10.0 * np.log10(s["factor"])) for s in plans[b]["scales"]]} for b, n in counts.items()}
        for b, n in counts.items():
            log(f"rows {rows} budget {b:5.2f} a ping: {n} false detections in {pings} pings = {n / pings:.3f} a ping, {n / (b * pings):.2f} +- {np.sqrt(max(n, 1)) / (b * pings):.2f} of the budget")
        if store is not None:
            store.write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


# --- the default budget, counted directly (issue sonar-ydi) -----------------------------------------------------------

# The maps the default budget is counted on: D-134's (the long-range array, 0.8 km of window) and a second one per row
# count. One row: the flank array (configs/sonars/flank_32: another sonar, a 6-10 kHz band, so 15 samples in a 2 m cell
# where D-134's map had 8, and a cell mean of 10.8 looks, not 5.5), at baseband with the band a quarter of the sample
# rate as in D-134's map, over the same 0.8 km. Two and three rows: no other sonar has stacked rows, so the static
# arrays (popoto_static_2row, _3row) over their whole deployed window, 75 m to 3 km: 3.7 times the cells of D-134's map
# (thresholds 0.2 dB higher) and its near end at 75 m. Bearings -60 to 60 degrees every 0.5, as deployed for all.
DEFAULT_MAPS = {
    "long_range": {r: (SONARS[r], WINDOW) for r in (1, 2, 3)},
    "flank": {1: ("flank_32", {"receive": {"kind": "baseband", "sample_rate": 16000.0, "window": {"range": [900.0, 1700.0]}}})},
    "static": {r: (f"popoto_static_{r}row", {"receive": {"kind": "baseband", "sample_rate": 8000.0}}) for r in (2, 3)},
}
DEFAULT_BUDGET = 1e-3          # cfar.false_alarms_per_ping as shipped (live.DEFAULTS, detector.hpp)
# POP-3's false-alarm requirement (docs/DESIGN.md, `false_alarms_per_ping <= 0.001`; tools/reference_plan.py), which the
# 10 000-ping proof of D-349 is judged against beside the long-range builds' own budget (2e-4 a ping since D-349).
REQUIREMENT_PER_PING = 1e-3
MIN_SNR_DB = float(live.DEFAULTS["min_snr_db"])      # the chain's floor on what it reports (9 dB)


def poisson_interval(n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Garwood) two-sided interval for the mean of a Poisson count n."""
    from scipy.stats import chi2
    a = 1.0 - level
    lo = 0.0 if n == 0 else 0.5 * chi2.ppf(0.5 * a, 2 * n)
    return float(lo), float(0.5 * chi2.ppf(1.0 - 0.5 * a, 2 * n + 2))


def noise_pings(shape, complex_samples: bool, pings: int, seed: int, workers: int, streams=None):
    """White Gaussian noise for `pings` records of `shape`, as receiver.add_noise draws it (NOISE_RMS per real component),
    drawn on `workers` threads (NumPy lets go of the interpreter while it draws), in order. Ping i always gets the stream
    SeedSequence(seed).spawn(pings)[i], whatever the number of workers (`streams`: those streams given instead)."""
    from concurrent.futures import ThreadPoolExecutor
    if streams is None:
        streams = np.random.SeedSequence(seed).spawn(pings)

    def draw(i):
        rng = np.random.Generator(np.random.PCG64(streams[i]))
        if complex_samples:
            x = rng.standard_normal(tuple(shape) + (2,), dtype=np.float32)
            x *= np.float32(NOISE_RMS)
            return x.view(np.complex64)[..., 0]
        x = rng.standard_normal(tuple(shape), dtype=np.float32)
        x *= np.float32(NOISE_RMS)
        return x

    with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
        ahead = 2 * max(workers, 1)
        futures = [pool.submit(draw, i) for i in range(min(ahead, pings))]
        for i in range(pings):
            x = futures[i].result()
            futures[i] = None
            if i + ahead < pings:
                futures.append(pool.submit(draw, i + ahead))
            yield x


def at_default(maps, rows_list, pings: int, seed: int, backend: str = "auto", budget: float = DEFAULT_BUDGET, workers: int = 4,
               max_seconds: float | None = None, log=say, store: Path | None = None) -> dict:
    """The detector as shipped (both tests, the constants in the code) at `budget` false detections a ping, through the
    C++ chain (engine cpp: the map and the detector's statistic on `backend`), on noise-only pings of each map: the
    false detections counted against the budget, with an exact 95 % Poisson interval. The chain's floor on what it
    reports (`min_snr_db`, 9 dB) is set to 0 here, so that the count is the detector's own (what the budget and the
    constants are about); what the chain as shipped reports, the detections above the floor, is counted beside it. Each
    detection is put down to the single-sample test when its strongest sample over the background reaches that test's
    threshold (with the training correction of a full window), else to the cell mean (`replay` splits them exactly).
    `max_seconds`: stop a map and row count early (said)."""
    out = {}
    for name in maps:
        for rows in rows_list:
            if rows not in DEFAULT_MAPS[name]:
                continue
            sonar_name, overrides = DEFAULT_MAPS[name][rows]
            sonar = SonarModel.load(sonar_name, overrides)
            tpl = sonar.make_record(core.Pose(), environment={"sound_speed": 1500.0})
            cfg = dict(CHAIN, engine="cpp", backend=backend, min_snr_db=0.0)     # the detector's own count (the floor below)
            if rows > 1:
                cfg["elevation"] = {}
            if budget != DEFAULT_BUDGET:
                cfg["cfar"] = {"false_alarms_per_ping": budget}
            plan = live.detector_plan(tpl, cfg, rows)
            s0 = plan["scales"][0]
            sample_db = float(10.0 * np.log10(s0["factor"] * core.training_correction(s0["pfa"], plan["train_cells"] * plan["train_looks_per_cell"])))
            arr = tpl.samples.array
            t0 = time.time()
            found, done, per_ping, detections = 0, 0, {}, []
            with LiveChain(cfg) as chain:
                key = f"{name}/{rows}"
                for i, x in enumerate(noise_pings(arr.shape, np.iscomplexobj(arr), pings, default_seed(seed, name, rows), workers)):
                    rec = tpl.copy()
                    rec.samples.array = x
                    rec.transmit.time_ns = int(i) * 20_000_000_000            # a ping every 20 s
                    dets = chain.process(rec)["detections"]
                    done += 1
                    found += len(dets)
                    per_ping[len(dets)] = per_ping.get(len(dets), 0) + 1
                    for d in dets:
                        detections.append({"ping": i, "range_m": d.get("range_m"), "bearing_deg": d.get("bearing_deg"), "snr_db": d.get("snr_db"),
                                           "extent_m": d.get("extent_m")})
                    if done % 10000 == 0:
                        log(f"{key}: {done} pings, {found} false detections, {(time.time() - t0) / done * 1e3:.1f} ms a ping")
                    if max_seconds is not None and time.time() - t0 > max_seconds:
                        log(f"{key}: stopped after {max_seconds:g} s at {done} pings")
                        break
                used = chain.backend.name if hasattr(chain.backend, "name") else str(chain.backend)
                thresholds = [s["threshold_db"] for s in chain.detector["scales"]]
            lo, hi = poisson_interval(found)
            reported = sum(1 for d in detections if d["snr_db"] is not None and d["snr_db"] > MIN_SNR_DB)
            r_lo, r_hi = poisson_interval(reported)
            by_sample = sum(1 for d in detections if d["snr_db"] is not None and d["snr_db"] >= sample_db)
            res = {"map": name, "sonar": sonar_name, "rows": rows, "pings": done, "asked": pings, "budget": budget, "backend": used,
                   "seconds": round(time.time() - t0, 1), "found": found, "per_ping": found / done, "ratio": found / (budget * done),
                   "ratio_95": [lo / (budget * done), hi / (budget * done)], "pings_by_count": {str(k): v for k, v in sorted(per_ping.items())},
                   "reported": reported, "reported_ratio": reported / (budget * done), "reported_ratio_95": [r_lo / (budget * done), r_hi / (budget * done)],
                   "min_snr_db": MIN_SNR_DB, "sample_test": by_sample, "cell_mean_only": found - by_sample, "sample_threshold_db": sample_db, "thresholds_db": thresholds,
                   "beams": plan["beams"], "cell_m": plan["cell_m"], "samples_per_cell": plan["samples_per_cell"], "resolution_m": plan["resolution_m"],
                   "looks": [s["looks"] for s in plan["scales"]], "tests": [s["tests"] for s in plan["scales"]], "search": [s["search"] for s in plan["scales"]],
                   "samples_shape": list(arr.shape), "detections": detections}
            out[f"{name}/{rows}"] = res
            log(f"{name} ({sonar_name}) rows {rows} on {used}: {found} false detections in {done} pings = {found / done:.2e} a ping, "
                f"{res['ratio']:.2f} of the budget (95 %: {res['ratio_95'][0]:.2f} to {res['ratio_95'][1]:.2f}); "
                f"single sample {by_sample}, cell mean only {found - by_sample}; above the chain's {MIN_SNR_DB:g} dB floor {reported} "
                f"= {res['reported_ratio']:.2f} ({res['reported_ratio_95'][0]:.2f} to {res['reported_ratio_95'][1]:.2f}); thresholds {', '.join(f'{t:.2f}' for t in thresholds)} dB; {res['seconds']} s")
            if store is not None:
                store.write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


def poisson_upper_one_sided(n: int, level: float = 0.95) -> float:
    """One-sided upper bound on the mean of a Poisson count n (n = 0: -ln(1 - level), about 3)."""
    from scipy.stats import chi2
    return float(0.5 * chi2.ppf(level, 2 * n + 2))


def chain_budget(chain_cfg: dict) -> float:
    """The false-alarm budget a chain's detector is planned for: its `cfar.false_alarms_per_ping` (else the chain's default,
    1e-3; the long-range builds deploy 2e-4 since D-349), plus opt-in `cell_false_alarms_per_ping` and, when
    `hull_span_m > 0`, `hull_false_alarms_per_ping` (sonar-5scv)."""
    cfar = chain_cfg.get("cfar") or {}
    total = float(cfar.get("false_alarms_per_ping", DEFAULT_BUDGET))
    if cfar.get("cell_false_alarms_per_ping") is not None:
        total += float(cfar["cell_false_alarms_per_ping"])
    if cfar.get("hull_false_alarms_per_ping") is not None and float(cfar.get("hull_span_m") or 0.0) > 0.0:
        total += float(cfar["hull_false_alarms_per_ping"])
    return total


def proof(found: int, pings: int, budget: float, requirement: float = REQUIREMENT_PER_PING) -> dict:
    """What a count of false detections shows (D-349's proof): the rate, its exact two-sided 95 % interval and one-sided 95 %
    upper bound, and whether that bound is at or under the chain's budget and under POP-3's requirement. A bound over a
    limit with the interval's lower end under it shows neither that the limit holds nor that it fails; `contradicts_*` says
    when the interval lies wholly above the limit."""
    lo, hi = poisson_interval(found)
    upper = poisson_upper_one_sided(found) / pings if pings else float("inf")
    return {"found": int(found), "pings": int(pings), "rate": found / pings if pings else None,
            "rate_95": [lo / pings, hi / pings] if pings else None, "rate_upper_95_one_sided": upper,
            "budget": float(budget), "requirement": float(requirement),
            "shows_budget_95": bool(upper <= budget), "shows_requirement_95": bool(upper <= requirement),
            "contradicts_budget_95": bool(pings and lo / pings > budget), "contradicts_requirement_95": bool(pings and lo / pings > requirement)}


def proof_line(p: dict) -> str:
    def verdict(shows, contradicts, limit):
        return f"shown at or under {limit:.0e}" if shows else (f"over {limit:.0e} (interval wholly above)" if contradicts else f"not shown under {limit:.0e}")
    return (f"{p['found']} in {p['pings']} pings, {p['rate']:.2e} a ping (95 %: {p['rate_95'][0]:.2e} to {p['rate_95'][1]:.2e}), one-sided 95 % "
            f"upper bound {p['rate_upper_95_one_sided']:.2e}: budget {verdict(p['shows_budget_95'], p['contradicts_budget_95'], p['budget'])}; "
            f"POP-3 {verdict(p['shows_requirement_95'], p['contradicts_requirement_95'], p['requirement'])}")


def pool(results) -> dict:
    """Several `--at-default --scene` JSONs of the same scene, build, `--set` list and chain on disjoint seeds, pooled per build
    (D-349: the 10 000-ping proof run as several jobs under the 3 h limit): the counts summed, `proof` on the sum for the
    deployed chain and for each variant every part ran. Refuses parts that differ in scene, set, chain or overlap in seeds."""
    out = {}
    for part in results:
        for build, r in part.items():
            o = out.setdefault(build, {"scene": r["scene"], "build": build, "set": r["set"], "chain": r["chain"], "budget": r.get("budget", DEFAULT_BUDGET),
                                       "parts": [], "pings": 0, "found": 0, "found_floor_0db": 0, "stopped_early": False, "variants": {}})
            if (r["scene"], r["set"], r["chain"]) != (o["scene"], o["set"], o["chain"]):
                raise ValueError(f"{build}: parts differ in scene, --set or chain; not pooled")
            for q in o["parts"]:
                if not (r["seeds"][1] < q["seeds"][0] or q["seeds"][1] < r["seeds"][0]):
                    raise ValueError(f"{build}: seeds {r['seeds']} overlap {q['seeds']}; not pooled")
            o["parts"].append({"seeds": r["seeds"], "pings": r["pings"], "found": r["found"], "stopped_early": r["stopped_early"]})
            o["pings"] += int(r["pings"])
            o["found"] += int(r["found"])
            o["found_floor_0db"] += int(r["found_floor_0db"])
            o["stopped_early"] = o["stopped_early"] or bool(r["stopped_early"])
            for name, v in (r.get("variants") or {}).items():
                w = o["variants"].setdefault(name, {"sets": v["sets"], "min_snr_db": v["min_snr_db"], "found": 0, "found_floor_0db": 0, "pings": 0, "parts": 0})
                w["found"] += int(v["found"])
                w["found_floor_0db"] += int(v["found_floor_0db"])
                w["pings"] += int(r["pings"])
                w["parts"] += 1
    for o in out.values():
        o["proof"] = proof(o["found"], o["pings"], o["budget"])
        for v in o["variants"].values():
            if v["parts"] == len(o["parts"]):
                v["proof"] = proof(v["found"], v["pings"], chain_budget(variant_chain(o["chain"], v["sets"])))
    return out


def parse_variant(text: str) -> tuple[str, list[str]]:
    """--variant NAME=KEY=VALUE[;KEY=VALUE...]: a named chain variant, dotted chain keys set on the deployed chain."""
    name, sep, rest = text.partition("=")
    if not sep or not name or not rest:
        raise ValueError(f"--variant {text!r}: NAME=KEY=VALUE[;KEY=VALUE...]")
    return name, [item for item in rest.split(";") if item]


def variant_chain(chain_cfg: dict, sets) -> dict:
    """The deployed chain with the variant's dotted keys set (VALUE read as YAML), at the detector's own floor (0 dB)."""
    import copy
    sys.path.insert(0, str(ROOT / "tools"))
    import doppler_tone_eval
    cfg = doppler_tone_eval.apply_sets(copy.deepcopy(chain_cfg), list(sets))
    cfg.pop("_sets", None)
    return cfg


def at_default_scene(scene: str, builds, pings: int, seed: int, backend: str = "auto", sets=(), batch: int = 20,
                     max_seconds: float | None = None, log=say, store: Path | None = None, attribute: bool = False,
                     variants=()) -> dict:
    """A deployed build's false detections at a site: the scene's target-free pings through the build's deployed chain
    (module docstring). `attribute` (opt-in): the same pings also through the same chain without the hull scale
    (`cfar.hull_span_m: 0.0`), at both floors: `found_no_hull`, `found_no_hull_floor_0db`. `variants` (opt-in, sonar-cl0q):
    [(name, [KEY=VALUE, ...])], each the deployed chain with those chain keys set, run on the same pings at a 0 dB floor;
    `variants[name]` holds its count at 0 dB and above its own floor (its `min_snr_db`, 9 dB unless set: counted on the 0 dB
    run's detections, which is what the floor does, `floor_check` holding the deployed chain to it), the exact intervals,
    its thresholds and, with `cfar.noise_model: map`, the measured looks of each ping. Returns {build: result}."""
    import contextlib
    import copy
    import warnings
    sys.path.insert(0, str(ROOT / "tools"))
    import doppler_bank_eval
    import doppler_tone_eval
    from gpusonar import buildspec as bs
    from gpusonar.config import load_scenario_config
    from gpusonar.sim.simulator import run_scenario
    sim_backend = doppler_tone_eval.sim_backend("host" if backend == "host" else "cuda" if backend == "cuda" else "host")
    out = {}
    for build in builds:
        sonar_name = bs.names(bs.load(build))["sonar"]
        base = doppler_tone_eval.apply_sets(load_scenario_config(scene, expand=False), list(sets) + [f"sonar={sonar_name}"])
        base.pop("_sets", None)
        base["scene"] = []
        interval = float(base.get("pings", {}).get("interval", 1.0))
        start = int(base.get("pings", {}).get("start_ns", 1_700_000_000_000_000_000))
        window = (((base.get("sonar_overrides") or {}).get("receive") or {}).get("window") or {}).get("range")   # the scene's receive window
        chain_cfg = dict(doppler_bank_eval.build_chain(build), engine="cpp", backend=backend)
        floor_cfg = dict(copy.deepcopy(chain_cfg), min_snr_db=0.0)
        bare = copy.deepcopy(chain_cfg)
        bare["cfar"] = dict(bare.get("cfar") or {}, hull_span_m=0.0)
        bare_cfgs = [bare, dict(copy.deepcopy(bare), min_snr_db=0.0)] if attribute else []
        bare_found = [0, 0]
        var_cfgs = [(name, variant_chain(chain_cfg, vs)) for name, vs in variants]
        vc_cfg = dict(var_cfgs)
        var_floor = {name: float(c.get("min_snr_db", MIN_SNR_DB)) for name, c in var_cfgs}
        var_found = {name: {"found": 0, "found_floor_0db": 0, "detections": [], "looks": [], "dilation": []} for name, _ in var_cfgs}
        floor_check = [0, 0]                   # the deployed chain: found at 9 dB, and the 0 dB run's detections above 9 dB
        t0 = time.time()
        done, found, found0, per_ping, detections, k = 0, 0, 0, {}, [], 0
        sim_s, chain_s = 0.0, 0.0                                    # wall seconds in the simulator and in the chains
        res = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with LiveChain(chain_cfg) as chain, LiveChain(floor_cfg) as chain0, contextlib.ExitStack() as more:
                bare_chains = [more.enter_context(LiveChain(c)) for c in bare_cfgs]
                var_chains = [(name, more.enter_context(LiveChain(dict(c, min_snr_db=0.0)))) for name, c in var_cfgs]
                while done < pings:
                    n = min(batch, pings - done)
                    cfg = copy.deepcopy(base)
                    cfg["seed"] = int(seed) + k
                    cfg["pings"] = dict(cfg.get("pings", {}), count=n, start_ns=start + int(round(done * interval * 1e9)))
                    t_sim = time.time()
                    records = run_scenario(cfg, backend=sim_backend).records
                    t_chain = time.time()
                    sim_s += t_chain - t_sim
                    for i, rec in enumerate(records):
                        dets = chain.process(rec.copy())["detections"]
                        dets0 = chain0.process(rec.copy() if bare_chains else rec)["detections"]
                        bare_dets = [c.process(rec.copy())["detections"] for c in bare_chains]
                        for j, bd in enumerate(bare_dets):
                            bare_found[j] += len(bd)
                        floor_check[0] += len(dets)
                        floor_check[1] += sum(1 for d in dets0 if d.get("snr_db") is not None and d["snr_db"] > MIN_SNR_DB)
                        for name, vc in var_chains:
                            vd = vc.process(rec.copy())["detections"]
                            v = var_found[name]
                            v["found_floor_0db"] += len(vd)
                            v["found"] += sum(1 for d in vd if d.get("snr_db") is not None and d["snr_db"] > var_floor[name])
                            plan = vc.detector or {}
                            if plan.get("noise_looks") is not None:
                                v["looks"].append(float(plan["noise_looks"]))
                                v["dilation"].append(float(plan.get("dilation", 1.0)))
                            for d in vd:
                                v["detections"].append({"ping": done + i, "range_m": d.get("range_m"), "bearing_deg": d.get("bearing_deg"),
                                                        "snr_db": d.get("snr_db"), "extent_m": d.get("extent_m")})
                        found += len(dets)
                        found0 += len(dets0)
                        per_ping[len(dets)] = per_ping.get(len(dets), 0) + 1
                        for d in dets0:
                            detections.append({"ping": done + i, "seed": int(seed) + k, "range_m": d.get("range_m"), "bearing_deg": d.get("bearing_deg"),
                                               "snr_db": d.get("snr_db"), "extent_m": d.get("extent_m"), "reported": any(
                                                   abs(e.get("range_m", 0.0) - d.get("range_m", 0.0)) < 1e-6 and abs(e.get("bearing_deg", 0.0) - d.get("bearing_deg", 0.0)) < 1e-6 for e in dets)})
                    chain_s += time.time() - t_chain
                    done += len(records)
                    k += 1
                    thresholds = [sc["threshold_db"] for sc in chain.detector["scales"]]
                    lo, hi = poisson_interval(found)
                    lo0, hi0 = poisson_interval(found0)
                    w = records[0].samples
                    res = {"scene": scene, "build": build, "sonar": sonar_name, "set": list(sets), "pings": done, "asked": pings, "batches": k,
                           "batch": batch, "seeds": [int(seed), int(seed) + k - 1], "backend": backend, "budget": chain_budget(chain_cfg),
                           "requirement_per_ping": REQUIREMENT_PER_PING,
                           "chain": {key: chain_cfg[key] for key in chain_cfg if key not in ("engine", "backend")},
                           "window_m": window,
                           "record_span_m": [float(w.start_time * records[0].environment.sound_speed / 2.0),
                                             float((w.start_time + w.n_samples / w.sample_rate) * records[0].environment.sound_speed / 2.0)],
                           "channels": int(w.n_channels), "thresholds_db": thresholds,
                           "found": found, "per_ping": found / done, "rate_95": [lo / done, hi / done],
                           "rate_upper_95_one_sided": poisson_upper_one_sided(found) / done,
                           "found_floor_0db": found0, "per_ping_floor_0db": found0 / done, "rate_95_floor_0db": [lo0 / done, hi0 / done],
                           "rate_upper_95_one_sided_floor_0db": poisson_upper_one_sided(found0) / done,
                           "pings_by_count": {str(c): v for c, v in sorted(per_ping.items())}, "seconds": round(time.time() - t0, 1),
                           "simulate_seconds": round(sim_s, 1), "chain_seconds": round(chain_s, 1), "chains_a_ping": 2 + len(bare_chains),
                           "stopped_early": False, "detections": detections}
                    res["proof"] = proof(found, done, res["budget"])            # D-349: the deployed chain against its budget and POP-3
                    if attribute:
                        res.update(found_no_hull=bare_found[0], found_no_hull_floor_0db=bare_found[1],
                                   rate_upper_95_one_sided_no_hull=poisson_upper_one_sided(bare_found[0]) / done)
                    if var_chains:
                        res["chains_a_ping"] += len(var_chains)
                        res["floor_check"] = {"found": floor_check[0], "floor_0db_above_floor": floor_check[1]}
                        res["variants"] = {}
                        for name, vs in variants:
                            v = var_found[name]
                            lo_v, hi_v = poisson_interval(v["found"])
                            lo0_v, hi0_v = poisson_interval(v["found_floor_0db"])
                            vc = dict(var_chains)[name]
                            entry = {"sets": list(vs), "min_snr_db": var_floor[name], "found": v["found"], "per_ping": v["found"] / done,
                                     "rate_95": [lo_v / done, hi_v / done], "rate_upper_95_one_sided": poisson_upper_one_sided(v["found"]) / done,
                                     "found_floor_0db": v["found_floor_0db"], "per_ping_floor_0db": v["found_floor_0db"] / done,
                                     "rate_95_floor_0db": [lo0_v / done, hi0_v / done],
                                     "thresholds_db": [sc["threshold_db"] for sc in (vc.detector or {}).get("scales", [])],
                                     "hull": (vc.detector or {}).get("hull"), "detections": v["detections"],
                                     "proof": proof(v["found"], done, chain_budget(vc_cfg[name]))}
                            if v["looks"]:
                                lk = np.asarray(v["looks"])
                                entry["noise_looks"] = {"mean": float(lk.mean()), "min": float(lk.min()), "max": float(lk.max()),
                                                        "pings": int(lk.size), "dilation_mean": float(np.mean(v["dilation"]))}
                            res["variants"][name] = entry
                    if store is not None:
                        out[build] = res
                        store.write_text(json.dumps(out, indent=1, default=float) + "\n")
                    log(f"{build} at {scene}: {done} target-free pings, {found} false detections (floor 0 dB: {found0}), "
                        f"rate <= {res['rate_upper_95_one_sided']:.2e} a ping (95 %, one-sided); {(time.time() - t0) / done:.2f} s a ping "
                        f"(simulator {sim_s / done:.2f} s, {2 + len(bare_chains)} chains {chain_s / done:.2f} s)")
                    if done >= pings or (max_seconds is not None and time.time() - t0 > max_seconds):
                        log(f"{build}: deployed chain " + proof_line(res["proof"])
                            + "".join(f"; variant {name}: " + proof_line(v["proof"]) for name, v in (res.get("variants") or {}).items()))
                    if max_seconds is not None and time.time() - t0 > max_seconds and done < pings:
                        res["stopped_early"] = True
                        log(f"{build}: stopped after {max_seconds:g} s at {done} pings of {pings}")
                        break
        out[build] = res
        if store is not None:
            store.write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


def default_seed(seed: int, name: str, rows: int) -> int:
    """The seed of the noise streams of one map and row count in `at_default`."""
    return seed + 1000 * rows + 100000 * list(DEFAULT_MAPS).index(name)


def replay(counted: dict, seed: int, log=say) -> dict:
    """Each test alone, exactly, on the pings where `at_default` counted false detections: those pings' noise is drawn
    again (ping i's stream does not depend on anything else), put through the Python chain on the host, and its map
    handed to the NumPy detector with the plan the chain made (both tests: the count to compare with the GPU's) and with
    one test at a time at its share of the budget. A test alone flags a subset of what both flag, so a ping where the
    GPU counted nothing gives nothing to either test alone (the map's last bits aside). The tests' counts then give
    each constant at the default budget: the table's value times found over asked (as `measure` does)."""
    out = {}
    plain = detect.multiscale
    for key, res in counted.items():
        name, rows = res["map"], int(res["rows"])
        sonar_name, overrides = DEFAULT_MAPS[name][rows]
        sonar = SonarModel.load(sonar_name, overrides)
        tpl = sonar.make_record(core.Pose(), environment={"sound_speed": 1500.0})
        cfg = dict(CHAIN, engine="python", backend="host", min_snr_db=0.0)
        if rows > 1:
            cfg["elevation"] = {}
        if float(res["budget"]) != DEFAULT_BUDGET:
            cfg["cfar"] = {"false_alarms_per_ping": float(res["budget"])}
        pings = sorted({int(d["ping"]) for d in res["detections"]})
        streams = np.random.SeedSequence(default_seed(seed, name, rows)).spawn(int(res["pings"]))
        arr = tpl.samples.array
        both, alone = 0, [0, 0]
        seen = []

        def spy(*args):
            seen.append(args)
            return plain(*args)

        detect.multiscale = spy
        try:
            with LiveChain(cfg) as chain:
                for i in pings:
                    x = next(noise_pings(arr.shape, np.iscomplexobj(arr), 1, 0, 1, streams=[streams[i]]))
                    rec = tpl.copy()
                    rec.samples.array = x
                    rec.transmit.time_ns = int(i) * 20_000_000_000
                    chain.process(rec)
                    args = seen.pop()
                    plan = args[-1]
                    both += len(plain(*args[:-1], plan)[0])
                    for which in (0, 1):
                        alone[which] += len(plain(*args[:-1], one_test(plan, which))[0])
        finally:
            detect.multiscale = plain
        share = float(res["budget"]) / 2.0 * int(res["pings"])
        tests = {}
        for which, test in TESTS:
            n = alone[which]
            lo, hi = poisson_interval(n)
            search = float(res["search"][which])
            tests[test] = {"found": n, "asked": share, "ratio": n / share, "ratio_95": [lo / share, hi / share], "search": search,
                           "constant": search * n / share, "constant_95": [search * lo / share, search * hi / share]}
        out[key] = {"gpu_found": res["found"], "replayed_pings": len(pings), "host_found": both, "tests": tests}
        log(f"{key}: {len(pings)} pings replayed on the host: {both} false detections (GPU {res['found']}); " + "; ".join(
            f"{t} alone {v['found']} = {v['ratio']:.2f} of its share (95 %: {v['ratio_95'][0]:.2f} to {v['ratio_95'][1]:.2f}), "
            f"constant {v['constant']:.3f} ({v['constant_95'][0]:.3f} to {v['constant_95'][1]:.3f}; table {v['search']:.3f})" for t, v in tests.items()))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pings", type=int, default=None)
    ap.add_argument("--rows", default="1,2,3")
    ap.add_argument("--budgets", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--search-factor", type=float, default=None, help="a flat factor for the thresholds used (2.5: the detector as it was)")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--json", default=None)
    ap.add_argument("--at-default", action="store_true", help="the shipped detector at the default budget through the C++ chain")
    ap.add_argument("--maps", default=",".join(DEFAULT_MAPS), help="--at-default: maps (long_range, flank, static)")
    ap.add_argument("--backend", default="auto", help="--at-default: auto, host or cuda")
    ap.add_argument("--budget", type=float, default=DEFAULT_BUDGET, help="--at-default: false detections a ping (default: as shipped)")
    ap.add_argument("--workers", type=int, default=4, help="--at-default: threads drawing the noise")
    ap.add_argument("--max-seconds", type=float, default=None, help="--at-default: stop each map and row count after this long")
    ap.add_argument("--replay", default=None, help="the JSON of an --at-default run (same --seed): each test alone on its pings, on the host")
    ap.add_argument("--scene", default=None, help="--at-default: a scene's target-free pings through deployed builds (--builds) instead of white noise")
    ap.add_argument("--builds", default=None, help="--at-default --scene: builds (configs/builds), comma separated")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="--at-default --scene: change the scene first")
    ap.add_argument("--batch", type=int, default=20, help="--at-default --scene: pings simulated at a time")
    ap.add_argument("--attribute", action="store_true", help="--at-default --scene: the same pings also without the hull scale")
    ap.add_argument("--pool", default=None, metavar="FILE[,FILE...]",
                    help="pool --at-default --scene JSONs of one scene, build and chain on disjoint seeds (D-349's proof in parts): the counts and the proof")
    ap.add_argument("--variant", action="append", default=[], metavar="NAME=KEY=VALUE[;KEY=VALUE]",
                    help="--at-default --scene: the same pings also through the deployed chain with these chain keys set (sonar-cl0q)")
    args = ap.parse_args(argv)
    rows = [int(r) for r in args.rows.split(",") if r]
    store = Path(args.json) if args.json else None
    if args.pool:
        got = pool([json.loads(Path(f).read_text()) for f in args.pool.split(",") if f])
        for build, o in got.items():
            say(f"{build} at {o['scene']} ({len(o['parts'])} parts{', one stopped early' if o['stopped_early'] else ''}): deployed chain " + proof_line(o["proof"]))
            for name, v in o["variants"].items():
                if "proof" in v:
                    say(f"  variant {name} ({';'.join(v['sets'])}): " + proof_line(v["proof"]))
        if store is not None:
            store.write_text(json.dumps(got, indent=1, default=float) + "\n")
    elif args.replay:
        got = replay(json.loads(Path(args.replay).read_text()), 20000 if args.seed is None else args.seed)
        if store is not None:
            store.write_text(json.dumps(got, indent=1, default=float) + "\n")
    elif args.at_default and args.scene:
        if not args.builds:
            ap.error("--scene needs --builds")
        at_default_scene(args.scene, [b for b in args.builds.split(",") if b], args.pings or 3000, 30000 if args.seed is None else args.seed,
                         args.backend, args.set, args.batch, args.max_seconds, store=store, attribute=args.attribute,
                         variants=[parse_variant(v) for v in args.variant])
    elif args.at_default:
        at_default([m for m in args.maps.split(",") if m], rows, args.pings or 100000, 20000 if args.seed is None else args.seed, args.backend,
                   args.budget, args.workers, args.max_seconds, store=store)
    elif args.verify:
        budgets = [float(b) for b in (args.budgets or "3,1").split(",") if b]
        verify(rows, args.pings or 200, budgets, 9000 if args.seed is None else args.seed, args.search_factor, store=store)
    else:
        budgets = [float(b) for b in (args.budgets or "3,1,0.3,0.1").split(",") if b]
        measure(rows, args.pings or 400, budgets, 4000 if args.seed is None else args.seed, args.search_factor, store=store)
    return 0


if __name__ == "__main__":
    sys.exit(main())
