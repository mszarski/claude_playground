#!/usr/bin/env python3
"""The 3 x 40 face study (issue sonar-qr88): the engineering numbers and the planner's margins of the candidate builds
popoto_face_3x40* beside the default popoto_face_3x32, from the build specs alone (gpusonar.buildspec, gpusonar.depthplan,
the same functions tools/reference_plan.py and tools/design_report.py use for docs/DESIGN.md and docs/design/derived.json).

    tools/face3x40_study.py [--json docs/tasks/face3x40_study.json] [--markdown] [--no-sites]

Every number is ours (arithmetic on the specs; the planner's illustrative sites and assumed target strengths). What it computes:

  * the row: length N d, the -3 dB horizontal beamwidth from the array factor at broadside, unshaded and with the chain's
    deployed aperture window (Hann, `gpusonar.live` DEFAULTS["window"], weights cos^2(pi u), u = (i - (N-1)/2) / N, as
    live._window_loss lays it), at the band's edges and centre and at 4, 5, 6, 7, 8, 9 kHz; the textbook 0.886 lambda / (N d);
  * pitch / lambda and the grating-lobe-free steering limit arcsin(lambda / d - 1) (every steer when d / lambda <= 0.5), against
    the deployed sector (`chain.bearings_deg` of the build's deployment file);
  * the row's gain against noise: 10 log10(N) (independent noise between hydrophones), the true directivity index against
    isotropic noise |sum w|^2 / sum w_i w_j sinc(2 d_ij / lambda) (sonar_equation.isotropic_noise_gain_db, what buildspec.budget
    uses), unshaded and Hann, and the long-line approximation 10 log10(2 L / lambda);
  * absorption (Francois-Garrison, acoustics.absorption_francois_garrison at 12 C, 35 psu, 50 m, pH 8) at the band centre and
    the two-way loss over 12 km;
  * the rows' vertical repeat angles arcsin(lambda / b) for each pair of rows (b their separation) and the whole face;
  * range resolution c / 2B, the time-bandwidth product B T, blind range c T / 2, ping interval and transmit duty, channels,
    boards and data rates (buildspec.describe);
  * the planner: the free-field 12 km margin of the ship-sized (+25 dB) target and the 50 % threshold (buildspec.performance), and
    per illustrative site the depth plan's recommended margin for each class (depthplan.plan, as docs/design/popoto_depth_planner.json),
    and the deep site at sea states 3, 4, 5 with the sea-state-5 site's bubble law (as reference_plan.requirement_designs).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from gpusonar import acoustics  # noqa: E402
from gpusonar import buildspec as bs  # noqa: E402
from gpusonar.sonar_equation import isotropic_noise_gain_db  # noqa: E402

BASELINE = "popoto_face_3x32"
CANDIDATES = ["popoto_face_3x40", "popoto_face_3x40_2ring", "popoto_face_3x40_4ring", "popoto_face_3x40_8k", "popoto_face_3x40_ss5"]
FREQS_HZ = [4000.0, 5000.0, 6000.0, 6500.0, 7000.0, 8000.0, 9000.0]
C = acoustics.NOMINAL_SOUND_SPEED
RANGE_M = 12000.0
CLASSES = ("large_submerged", "ship")


def hann_weights(n: int) -> np.ndarray:
    """The chain's aperture window as gpusonar.live._window_loss lays it: zero half a pitch beyond the ends."""
    u = (np.arange(n) - 0.5 * (n - 1)) / n
    return np.cos(np.pi * u) ** 2


def beamwidth_3db_deg(n: int, pitch: float, f: float, weights=None, c: float = C) -> float:
    """Full -3 dB width (deg) of the row's power pattern at broadside, from the array factor (fine grid, interpolated)."""
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    x = (np.arange(n) - 0.5 * (n - 1)) * pitch
    th = np.radians(np.linspace(0.0, 20.0, 200001))
    af = np.abs(np.exp(2j * np.pi * f / c * np.outer(np.sin(th), x)) @ w) / w.sum()
    p = 20.0 * np.log10(np.maximum(af, 1e-12))
    i = int(np.argmax(p < -3.0))
    t = np.interp(-3.0, [p[i], p[i - 1]], [th[i], th[i - 1]])
    return float(2.0 * np.degrees(t))


def grating_free_deg(pitch: float, f: float, c: float = C) -> float:
    """Steering limit (deg from broadside) with no grating lobe in visible space: 90 when d / lambda <= 0.5."""
    r = c / f / pitch - 1.0
    return 90.0 if r >= 1.0 else float(np.degrees(np.arcsin(r)))


def row_numbers(n: int, pitch: float, f: float, sector_deg: float) -> dict:
    lam = C / f
    x = np.arange(n) * pitch
    di = isotropic_noise_gain_db(x, f, C)
    di_hann = isotropic_noise_gain_db(x, f, C, weights=hann_weights(n))
    gl = grating_free_deg(pitch, f)
    return {"frequency_hz": f, "wavelength_m": lam, "pitch_over_wavelength": pitch / lam,
            "beamwidth_textbook_deg": float(np.degrees(0.886 * lam / (n * pitch))),
            "beamwidth_unshaded_deg": beamwidth_3db_deg(n, pitch, f), "beamwidth_hann_deg": beamwidth_3db_deg(n, pitch, f, hann_weights(n)),
            "grating_free_steering_deg": gl, "grating_lobe_in_deployed_sector": bool(gl < sector_deg),
            "gain_independent_noise_db": float(10.0 * np.log10(n)), "directivity_isotropic_db": float(di), "directivity_isotropic_hann_db": float(di_hann),
            "directivity_long_line_db": float(10.0 * np.log10(2.0 * n * pitch / lam)),
            "simulation_optimism_if_independent_db": float(10.0 * np.log10(n) - di)}


def absorption(f: float) -> dict:
    a = float(acoustics.absorption_francois_garrison(f, temperature=12.0, salinity=35.0, depth=50.0, ph=8.0)) * 1e3
    return {"frequency_hz": f, "db_per_km": a, "two_way_12km_db": 2.0 * 12.0 * a}


def repeat_angles(heights, f: float) -> dict:
    lam, out = C / f, {}
    hs = sorted(heights)
    pairs = [(hs[i], hs[j]) for i in range(len(hs)) for j in range(i + 1, len(hs))]
    for a, b in pairs:
        sep = b - a
        out[f"{a:+.2f}/{b:+.2f} m ({sep:.2f} m)"] = float(np.degrees(np.arcsin(lam / sep))) if lam / sep < 1.0 else None
    return out


def build_numbers(name: str, sites: bool = True) -> dict:
    spec = bs.load(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = bs.derive(spec)
        perf = bs.performance(d)
    n, pitch = d["per_row"][0], d["pitch_m"]
    f_lo, f_hi = d["band_hz"]
    fc = d["centre_hz"]
    deploy = d["deploy"] or {}
    sector = max(abs(float(x)) for x in ((deploy.get("chain") or {}).get("bearings_deg") or [-40.0, 40.0])[:2])
    pj = spec["projector"]
    out = {
        "build": name, "sonar": d["name"], "title": spec.get("title"), "projector_model": pj.get("model"),
        "rows": d["rows"], "per_row": n, "channels": d["channels"], "boards": d["n_boards"], "pitch_m": pitch,
        "row_length_m": n * pitch, "row_extent_m": d["row_length_m"], "heights_m": d["heights_m"],
        "band_hz": [f_lo, f_hi], "centre_hz": fc, "pulse_s": d["pulse_s"], "source_level_db_rms": d["source_level_db"],
        "range_resolution_m": C / (2.0 * (f_hi - f_lo)), "time_bandwidth": (f_hi - f_lo) * d["pulse_s"], "blind_range_m": d["blind_range_m"],
        "ping_interval_s": d["ping_interval_s"], "duty": d["pulse_s"] / d["ping_interval_s"],
        "rate_channel_bit_s": d["rate_channel_bit_s"], "rate_total_bit_s": d["rate_total_bit_s"], "record_bytes_per_hour": d["record_bytes_per_hour"],
        "deployed_sector_deg": sector,
        "per_frequency": {f"{f:g}": row_numbers(n, pitch, f, sector) for f in sorted(set(FREQS_HZ + [f_lo, fc, f_hi]))},
        "band": {k: row_numbers(n, pitch, f, sector) for k, f in (("low", f_lo), ("centre", fc), ("high", f_hi))},
        "absorption": {k: absorption(f) for k, f in (("low", f_lo), ("centre", fc), ("high", f_hi))},
        "repeat_angles_deg": {f"{f:g}": repeat_angles(d["heights_m"], f) for f in sorted({5000.0, 8000.0, fc})},
        "planner_free_field": {"threshold_db": perf["detection"]["threshold_db"], "rows_detection_gain_db": perf["rows_detection_gain_db"],
                               "gain_isotropic_noise_db": perf["gain_isotropic_noise_db"], "noise_spectrum_db": perf["noise_spectrum_db"],
                               "row_snr_ship_12km_db": perf["row_snr_db"]["ship"][str(RANGE_M)], "margin_ship_12km_db": perf["margin_db"]["ship"][str(RANGE_M)],
                               "margin_small_12km_db": perf["margin_db"]["small"][str(RANGE_M)], "reach_ship_m": perf["reach_ship_m"],
                               "pd_ship_12km": perf["detection_probability"]["ship"][str(RANGE_M)]},
    }
    if sites:
        out["planner_sites"] = site_margins(spec, d)
    return out


def site_margins(spec: dict, d: dict) -> dict:
    """Per illustrative site and class: the depth plan's recommended margin at 12 km (popoto_depth_planner's numbers), and the
    deep site at sea states 3, 4, 5 with the sea-state-5 site's bubble law (reference_plan.requirement_designs' construction)."""
    from gpusonar import depthplan, environment
    classes = bs.target_classes_of(spec, range_m=RANGE_M)
    envs = bs.environments_of(spec)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for env in envs:
            pl = depthplan.plan(d, env, classes)
            out[env["name"]] = {c: {"margin_db": pl["classes"][c]["recommended"]["margin_db"], "own_depth_m": pl["classes"][c]["recommended"]["own_depth_m"],
                                    "free_field_margin_db": pl["classes"][c]["free_field_margin_db"], "limited_by": pl["classes"][c]["recommended"]["limited_by"]}
                                for c in CLASSES if c in pl["classes"]}
        all_envs = environment.load_list("illustrative")
        law = next((e.get("bubble_model") for e in all_envs if e["name"] == "deep_no_bottom_return_sea_state_5"), None)
        deep = next(e for e in all_envs if e["name"] == "deep_no_bottom_return")
        for ss in (3, 4, 5):
            env = {**{k: v for k, v in copy.deepcopy(deep).items() if k not in ("wind_speed_m_s", "sea_state", "bubble_model")},
                   "name": f"deep_no_bottom_return__ss{ss}__{law}", "sea_state": ss, "bubble_model": law}
            pl = depthplan.plan(d, env, classes)
            out[env["name"]] = {c: {"margin_db": pl["classes"][c]["recommended"]["margin_db"], "own_depth_m": pl["classes"][c]["recommended"]["own_depth_m"],
                                    "free_field_margin_db": pl["classes"][c]["free_field_margin_db"], "limited_by": pl["classes"][c]["recommended"]["limited_by"]}
                                for c in CLASSES if c in pl["classes"]}
    return out


def study(names=None, sites: bool = True) -> dict:
    names = names or [BASELINE] + CANDIDATES
    return {"what": "tools/face3x40_study.py: engineering numbers and planner margins of the 3 x 40 candidates beside the default 3 x 32 (ours)",
            "baseline": BASELINE, "sound_speed_m_s": C, "range_m": RANGE_M,
            "builds": {n: build_numbers(n, sites) for n in names}}


# --- the measurement: the deep site at 12 km through the real chain (tools/doppler_gpu_runs.sh deep12 with builds) -----------

# (build, deep12 case): what each variant of the study is. `ss3_baseline` on a build is that build's own transmission.
VARIANTS = {
    "3x32_1ring_197": ("popoto_face_3x32", "ss3_baseline", "3 x 32 at 0.15 m (4.8 m), 4-6 kHz 2 s HFM, 197 dB (the default; control)"),
    "3x40_1ring_197": ("popoto_face_3x40", "ss3_baseline", "3 x 40 at 0.09 m (3.6 m), 4-6 kHz 2 s HFM, one T170 ring, 197 dB"),
    "3x40_4ring_210": ("popoto_face_3x40_4ring", "ss3_baseline", "3 x 40, 5-8 kHz 2 s HFM, four stacked T170 rings, 210 dB"),
    "3x40_2ring_203": ("popoto_face_3x40_2ring", "ss3_baseline", "3 x 40, 4-6 kHz 2 s HFM, two stacked T170 rings, 203 dB"),
    "3x40_8k_1ring_197": ("popoto_face_3x40_8k", "ss3_baseline", "3 x 40, 7-9 kHz 2 s HFM, one T170 ring, 197 dB (level above 8 kHz unconfirmed)"),
    "3x40_8k_2ring_203": ("popoto_face_3x40_8k", "ss3_hfm2p203", "3 x 40, 7-9 kHz 2 s HFM (sampled), two T170 rings, 203 dB (level above 8 kHz unconfirmed)"),
}
SCENE = "popoto_12km_deep_sea_state_5"
SCENE_SEED = 61
TARGETS = ("closing", "oblique", "crossing", "ship", "point")
CONTROL_TOLERANCE_DB = 0.2     # D-260: regenerated parts "within 0.2 dB"; detections must be the same pings


def _seed_of(stem: str, case: str) -> int:
    rest = stem[len(f"deep12_{case}"):]
    return SCENE_SEED if not rest else int(rest[2:])


def measured(folder, job: str | None = None, tree: str | None = None, seeds=(SCENE_SEED, 62, 63)) -> dict:
    """The deep12 JSONs of a builds run (<folder>/builds/<build>/deep12_<case>[_s<seed>].json) reduced as tools/deep12_eval.py
    reduces its own (deep12_eval.measured: C++ engine; detected pings, mean margin over the detected pings, tracked, class; the
    Python engine's margins where it ran), with the target-free pings' false detections at the default budget. A variant or seed
    with no JSON is listed under `not_run`, never estimated. The control (the default 3 x 32) is set against the committed
    docs/tasks/doppler_deep12_eval.json ss3_baseline."""
    import deep12_eval
    folder = Path(folder)
    rows, not_run, runs = [], [], {}
    for key, (build, case, what) in VARIANTS.items():
        for seed in seeds:
            name = f"deep12_{case}" + ("" if seed == SCENE_SEED else f"_s{seed}")
            path = folder / "builds" / build / f"{name}.json"
            if not path.exists():
                not_run.append({"variant": key, "build": build, "case": case, "seed": seed})
                continue
            res = json.loads(path.read_text())
            m = deep12_eval.measured(res, False)
            bg = (res.get("background") or {}).get("default") or {}
            runs[f"{key}/s{seed}"] = {"variant": key, "build": build, "case": case, "seed": seed, "pings": res["pings"], "channels": res["channels"],
                                      "transmit": res.get("transmit"), "set": res.get("set"), "background_pings": bg.get("pings"),
                                      "false_detections": bg.get("off"), "false_detections_at_3_a_ping": ((res.get("background") or {}).get("3.0") or {}).get("off")}
            for label in TARGETS:
                x = m[label]
                rows.append({"variant": key, "build": build, "case": case, "seed": seed, "target": label, "detected": x["detected"], "pings": x["pings"],
                             "margin_db": x["margin_db"], "margin_pings_db": x["margin_pings_db"], "tracked": x["tracked"], "kind": x["kind"],
                             "threshold_db": x["threshold_db"], "engines_max_difference_db": x.get("engines_max_difference_db"),
                             "engines_same_detections": x.get("engines_same_detections")})
    table = {}
    for key, (build, case, what) in VARIANTS.items():
        mine = [r for r in rows if r["variant"] == key]
        if not mine:
            table[key] = {"what": what, "build": build, "case": case, "status": "not run"}
            continue
        done = sorted({r["seed"] for r in mine})
        per = {}
        for label in TARGETS:
            rs = [r for r in mine if r["target"] == label]
            margins = [r["margin_db"] for r in rs if r["margin_db"] is not None]
            per[label] = {"detected": sum(r["detected"] for r in rs), "pings": sum(r["pings"] for r in rs),
                          "margin_db": float(np.mean(margins)) if margins else None,
                          "margin_db_by_seed": {str(r["seed"]): r["margin_db"] for r in rs},
                          "detected_by_seed": {str(r["seed"]): r["detected"] for r in rs}}
        fa = [runs[f"{key}/s{sd}"] for sd in done]
        table[key] = {"what": what, "build": build, "case": case, "status": "run", "seeds": done, "targets": per,
                      "false_detections": sum(x["false_detections"] or 0 for x in fa), "background_pings": sum(x["background_pings"] or 0 for x in fa),
                      "accepted_first_seed": all(2 * r["detected"] >= r["pings"] for r in mine if r["seed"] == done[0])}
    out = {"what": "tools/face3x40_study.py --measured: the 3 x 40 candidates and the 3 x 32 control at the deep site at 12 km, sea state 3, "
                   "through the simulator and the live chain (ours; one scene; illustrative site; assumed target strengths)",
           "scene": SCENE, "sea_state": 3, "job": job, "tree": tree, "seeds_planned": list(seeds),
           "pings_per_run": 6, "target_free_pings_per_run": 4, "engines": "C++ (and Python on ss3_baseline)",
           "variants": table, "runs": runs, "rows": rows, "not_run": not_run}
    out["control"] = control_check(rows)
    return out


def control_check(rows) -> dict:
    """The control (3 x 32, scene seed) against the committed docs/tasks/doppler_deep12_eval.json ss3_baseline: the same detected
    pings, the mean margins within CONTROL_TOLERANCE_DB. Its result is `reproduced`."""
    ref = json.loads((ROOT / "docs" / "tasks" / "doppler_deep12_eval.json").read_text())
    want = {r["target"]: r for r in ref["rows"] if r["case"] == "ss3_baseline"}
    got = {r["target"]: r for r in rows if r["variant"] == "3x32_1ring_197" and r["seed"] == SCENE_SEED}
    if not got:
        return {"reproduced": None, "why": "control not run"}
    per = {}
    for label in TARGETS:
        w, g = want[label], got[label]
        diff = None if (w["measured_margin_db"] is None or g["margin_db"] is None) else g["margin_db"] - w["measured_margin_db"]
        per[label] = {"committed_detected": w["measured_detected"], "detected": g["detected"], "committed_margin_db": w["measured_margin_db"],
                      "margin_db": g["margin_db"], "difference_db": diff}
    ok = all(p["committed_detected"] == p["detected"] and (p["difference_db"] is None or abs(p["difference_db"]) <= CONTROL_TOLERANCE_DB) for p in per.values())
    return {"reproduced": ok, "tolerance_db": CONTROL_TOLERANCE_DB, "against": "docs/tasks/doppler_deep12_eval.json ss3_baseline (D-262, job 6b0a8a7854072e8b716cb7a8)",
            "targets": per}


def markdown(S: dict) -> str:
    B = S["builds"]
    L = ["| Build | Band | SL dB | Beam -3 dB at centre, unshaded / Hann | DI isotropic / 10 log N | Free-field ship margin 12 km |",
         "| --- | --- | --- | --- | --- | --- |"]
    for n, b in B.items():
        c = b["band"]["centre"]
        L.append(f"| `{n}` | {b['band_hz'][0] / 1e3:g}-{b['band_hz'][1] / 1e3:g} kHz | {b['source_level_db_rms']:g} | {c['beamwidth_unshaded_deg']:.2f} / {c['beamwidth_hann_deg']:.2f} deg | "
                 f"{c['directivity_isotropic_db']:.2f} / {c['gain_independent_noise_db']:.2f} dB | {b['planner_free_field']['margin_ship_12km_db']:+.2f} dB |")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--no-sites", action="store_true", help="skip the per-site depth plans (the slow part)")
    ap.add_argument("--builds", nargs="*")
    ap.add_argument("--measured", metavar="DIR", help="reduce a deep12 builds run (the job's upload folder) instead; with --json")
    ap.add_argument("--job", help="--measured: the Hugging Face job id(s) the folder came from")
    ap.add_argument("--tree", help="--measured: the tree (commit) the job ran")
    a = ap.parse_args(argv)
    if a.measured:
        sys.path.insert(0, str(ROOT / "tools"))
        M = measured(a.measured, a.job, a.tree)
        if a.json:
            Path(a.json).write_text(json.dumps(M, indent=1) + "\n")
        for k, v in M["variants"].items():
            print(k, v["status"], {t: (x["detected"], x["pings"], None if x["margin_db"] is None else round(x["margin_db"], 2)) for t, x in (v.get("targets") or {}).items()},
                  v.get("false_detections"))
        print("control:", M["control"].get("reproduced"))
        return 0
    S = study(a.builds, sites=not a.no_sites)
    if a.json:
        Path(a.json).write_text(json.dumps(S, indent=1) + "\n")
    print(markdown(S) if a.markdown or not a.json else f"wrote {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
