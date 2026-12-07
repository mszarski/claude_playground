#!/usr/bin/env python3
"""The 3 x 40 face study (issue sonar-qr88): the engineering numbers and the planner's margins of the candidate builds
flank_face_3x40* beside the default flank_face_3x32, from the build specs alone (gpusonar.buildspec, gpusonar.depthplan,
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
    per illustrative site the depth plan's best margin at 12 km for each class (depthplan.plan, as docs/design/flank_depth_planner.json),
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

BASELINE = "flank_face_3x32"
CANDIDATES = ["flank_face_3x40", "flank_face_3x40_2ring", "flank_face_3x40_4ring", "flank_face_3x40_8k", "flank_face_3x40_ss5"]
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
    w_sum = w.sum()
    x = (np.arange(n) - 0.5 * (n - 1)) * pitch
    th = np.radians(np.linspace(0.0, 20.0, 200001))

    def eval_p(t_slice):
        af = np.abs(np.exp(2j * np.pi * f / c * np.outer(np.sin(t_slice), x)) @ w) / w_sum
        return 20.0 * np.log10(np.maximum(af, 1e-12))

    step = 250
    pc = eval_p(th[::step])
    k = int(np.argmax(pc < -3.0))
    lo = max(0, (k - 1) * step) if k > 0 else 0
    hi = min(len(th), k * step + 1) if k > 0 else len(th)
    ps = eval_p(th[lo:hi])
    j = int(np.argmax(ps < -3.0))
    i = lo + j
    p_prev = ps[j - 1] if j > 0 else float(eval_p(th[i - 1:i])[0])
    t = np.interp(-3.0, [ps[j], p_prev], [th[i], th[i - 1]])
    return float(2.0 * np.degrees(t))


def grating_free_deg(pitch: float, f: float, c: float = C) -> float:
    """Steering limit (deg from broadside) with no grating lobe in visible space: 90 when d / lambda <= 0.5."""
    r = c / f / pitch - 1.0
    return 90.0 if r >= 1.0 else float(np.degrees(np.arcsin(r)))


import functools


@functools.lru_cache(maxsize=None)
def _row_numbers_cached(n: int, pitch: float, f: float, sector_deg: float) -> dict:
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


def row_numbers(n: int, pitch: float, f: float, sector_deg: float) -> dict:
    return dict(_row_numbers_cached(int(n), float(pitch), float(f), float(sector_deg)))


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
        "projector_m": d["projector_m"],
        "direct": {k: d["direct"][k] for k in ("nearest_m", "level_db", "over_full_scale_db", "over_full_scale_farthest_db", "hydrophones_overloaded")},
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


def _at_12km(pl: dict) -> dict:
    """Per class of a depth plan: its best margin at 12 km over own depth, that own depth, the free-field margin and what limits
    (depthplan.at_range_of_interest: the margin-planned depth, which the planner recommends wherever the class is held at 12 km;
    where it is not, the planner recommends the reach-planned depth instead, sonar-9c0x, and this study keeps the 12 km figure)."""
    from gpusonar import depthplan
    out = {}
    for c in CLASSES:
        if c in pl["classes"]:
            m = depthplan.at_range_of_interest(pl["classes"][c])
            out[c] = {"margin_db": m["margin_db"], "own_depth_m": m["own_depth_m"], "free_field_margin_db": pl["classes"][c]["free_field_margin_db"], "limited_by": m["limited_by"]}
    return out


def site_margins(spec: dict, d: dict) -> dict:
    """Per illustrative site and class: the depth plan's best margin at 12 km (flank_depth_planner's numbers), and the
    deep site at sea states 3, 4, 5 with the sea-state-5 site's bubble law (reference_plan.requirement_designs' construction)."""
    from gpusonar import depthplan, environment
    classes = bs.target_classes_of(spec, range_m=RANGE_M)
    envs = bs.environments_of(spec)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for env in envs:
            pl = depthplan.plan(d, env, classes)
            out[env["name"]] = _at_12km(pl)
        all_envs = environment.load_list("illustrative")
        law = next((e.get("bubble_model") for e in all_envs if e["name"] == "deep_no_bottom_return_sea_state_5"), None)
        deep = next(e for e in all_envs if e["name"] == "deep_no_bottom_return")
        for ss in (3, 4, 5):
            env = {**{k: v for k, v in copy.deepcopy(deep).items() if k not in ("wind_speed_m_s", "sea_state", "bubble_model")},
                   "name": f"deep_no_bottom_return__ss{ss}__{law}", "sea_state": ss, "bubble_model": law}
            pl = depthplan.plan(d, env, classes)
            out[env["name"]] = _at_12km(pl)
    return out


def study(names=None, sites: bool = True) -> dict:
    names = names or [BASELINE, "flank_face_3x32_ss5"] + CANDIDATES
    return {"what": "tools/face3x40_study.py: engineering numbers and planner margins of the 3 x 40 candidates beside the default 3 x 32 (ours)",
            "baseline": BASELINE, "sound_speed_m_s": C, "range_m": RANGE_M,
            "builds": {n: build_numbers(n, sites) for n in names}}


# --- the measurement: the deep site at 12 km through the real chain (tools/doppler_gpu_runs.sh deep12 with builds) -----------

# (build, deep12 case): what each variant of the study is. `ss3_baseline` on a build is that build's own transmission.
VARIANTS = {
    "3x32_1ring_197": ("flank_face_3x32", "ss3_baseline", "3 x 32 at 0.15 m (4.8 m), 4-6 kHz 2 s HFM, 197 dB (the default; control)"),
    "3x40_1ring_197": ("flank_face_3x40", "ss3_baseline", "3 x 40 at 0.09 m (3.6 m), 4-6 kHz 2 s HFM, one T170 ring, 197 dB"),
    "3x40_4ring_210": ("flank_face_3x40_4ring", "ss3_baseline", "3 x 40, 5-8 kHz 2 s HFM, four stacked T170 rings, 210 dB"),
    "3x40_2ring_203": ("flank_face_3x40_2ring", "ss3_baseline", "3 x 40, 4-6 kHz 2 s HFM, two stacked T170 rings, 203 dB"),
    "3x40_8k_1ring_197": ("flank_face_3x40_8k", "ss3_baseline", "3 x 40, 7-9 kHz 2 s HFM, one T170 ring, 197 dB (level above 8 kHz unconfirmed)"),
    "3x40_8k_2ring_203": ("flank_face_3x40_8k", "ss3_hfm2p203", "3 x 40, 7-9 kHz 2 s HFM (sampled), two T170 rings, 203 dB (level above 8 kHz unconfirmed)"),
    "3x32_2ring_203": ("flank_face_3x32", "ss3_hfm2p203", "3 x 32, 4-6 kHz 2 s HFM (sampled), two T170 rings, 203 dB (the 3 x 32 with the two-ring source)"),
    "3x32_ss5_4s_203": ("flank_face_3x32_ss5", "ss5_baseline", "3 x 32, 4-6 kHz 4 s HFM, two T170 rings, 203 dB, at sea state 5 (the shipped sea-state-5 alternate)"),
    "3x40_ss5_4s_203": ("flank_face_3x40_ss5", "ss5_baseline", "3 x 40, 4-6 kHz 4 s HFM, two T170 rings, 203 dB, at sea state 5"),
}
SCENE = "flank_12km_deep_sea_state_5"
SCENE_SEED = 61
TARGETS = ("closing", "oblique", "crossing", "ship", "point")
CONTROL_TOLERANCE_DB = 0.2     # D-260: regenerated parts "within 0.2 dB"; detections must be the same pings


def _seed_of(stem: str, case: str) -> int:
    rest = stem[len(f"deep12_{case}"):]
    return SCENE_SEED if not rest else int(rest[2:])


def measured(folder, job: str | None = None, tree: str | None = None, seeds=(SCENE_SEED, 62, 63), note: str | None = None) -> dict:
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
                      "accepted_first_seed": all(2 * r["detected"] >= r["pings"] for r in mine if r["seed"] == done[0]),
                      "accepted_by_seed": {str(sd): all(2 * r["detected"] >= r["pings"] for r in mine if r["seed"] == sd) for sd in done},
                      "false_detections_by_seed": {str(sd): runs[f"{key}/s{sd}"]["false_detections"] for sd in done}}
    out = {"what": "tools/face3x40_study.py --measured: the 3 x 40 candidates and the 3 x 32 control at the deep site at 12 km, sea state 3, "
                   "through the simulator and the live chain (ours; one scene; illustrative site; assumed target strengths)",
           "scene": SCENE, "sea_state": "3 (the ss5_* variants: 5)", "job": job, "tree": tree, "note": note, "seeds_planned": list(seeds),
           "pings_per_run": 6, "target_free_pings_per_run": 4, "engines": "C++ (and Python on ss3_baseline)",
           "variants": table, "runs": runs, "rows": rows, "not_run": not_run}
    out["control"] = control_check(rows)
    out["control_ss5"] = control_check(rows, "3x32_ss5_4s_203", "candidate_ss5_hfm4p203")
    return out


def control_check(rows, variant: str = "3x32_1ring_197", case: str = "ss3_baseline") -> dict:
    """The control (3 x 32, scene seed) against the committed docs/tasks/doppler_deep12_eval.json ss3_baseline: the same detected
    pings, the mean margins within CONTROL_TOLERANCE_DB. Its result is `reproduced`."""
    ref = json.loads((ROOT / "docs" / "tasks" / "doppler_deep12_eval.json").read_text())
    want = {r["target"]: r for r in ref["rows"] if r["case"] == {"candidate_ss5_hfm4p203": "ss5_hfm4p203"}.get(case, case)}
    got = {r["target"]: r for r in rows if r["variant"] == variant and r["seed"] == SCENE_SEED}
    if not got:
        return {"reproduced": None, "why": "control not run"}
    per = {}
    for label in TARGETS:
        w, g = want[label], got[label]
        diff = None if (w["measured_margin_db"] is None or g["margin_db"] is None) else g["margin_db"] - w["measured_margin_db"]
        per[label] = {"committed_detected": w["measured_detected"], "detected": g["detected"], "committed_margin_db": w["measured_margin_db"],
                      "margin_db": g["margin_db"], "difference_db": diff}
    ok = all(p["committed_detected"] == p["detected"] and (p["difference_db"] is None or abs(p["difference_db"]) <= CONTROL_TOLERANCE_DB) for p in per.values())
    against = ("docs/tasks/doppler_deep12_eval.json ss3_baseline (D-262, job 6b0a8a7854072e8b716cb7a8)" if case == "ss3_baseline" else
               "docs/tasks/doppler_deep12_eval.json ss5_hfm4p203 (D-260's candidate_ss5_hfm4p203, sampled; the build sends the analytic sweep)")
    return {"reproduced": ok, "tolerance_db": CONTROL_TOLERANCE_DB, "against": against,
            "targets": per}


DOC = ROOT / "docs" / "tasks" / "FACE_3X40_STUDY.md"
STUDY_JSON = ROOT / "docs" / "tasks" / "face3x40_study.json"
MEASURED_JSON = ROOT / "docs" / "tasks" / "face3x40_deep12_eval.json"
BEGIN, END = "<!-- generated by tools/face3x40_study.py --doc from the committed JSON: do not edit -->", "<!-- end of generated -->"
FAMILY = {"flank_face_3x32": "3 x 32", "flank_face_3x32_ss5": "3 x 32", "flank_face_3x40": "3 x 40", "flank_face_3x40_2ring": "3 x 40",
          "flank_face_3x40_4ring": "3 x 40", "flank_face_3x40_8k": "3 x 40", "flank_face_3x40_ss5": "3 x 40"}


def _f(v, fmt="{:+.2f}"):
    return "—" if v is None else fmt.format(v)


def doc_tables(S: dict, M: dict) -> str:
    """The generated part of docs/tasks/FACE_3X40_STUDY.md: every number in it is read from the two committed JSONs."""
    B = S["builds"]
    L = [BEGIN, "", "#### Table 1. The two array options side by side (ours; `docs/tasks/face3x40_study.json`)", "",
         "| | 3 x 32 (default) | 3 x 40 (alternate) |", "| --- | --- | --- |"]
    a, b = B["flank_face_3x32"], B["flank_face_3x40"]
    rows = [("Row: hydrophones x pitch, length", lambda x: f"{x['per_row']} x {x['pitch_m']:g} m, {x['row_length_m']:.2f} m"),
            ("Channels, boards", lambda x: f"{x['channels']}, {x['boards']}"),
            ("Data rate, all channels", lambda x: f"{x['rate_total_bit_s'] / 1e6:.1f} Mbit/s"),
            ("Beam -3 dB at 5 kHz, unshaded / Hann", lambda x: f"{x['per_frequency']['5000']['beamwidth_unshaded_deg']:.2f} / {x['per_frequency']['5000']['beamwidth_hann_deg']:.2f} deg"),
            ("Beam -3 dB at 8 kHz, unshaded / Hann", lambda x: f"{x['per_frequency']['8000']['beamwidth_unshaded_deg']:.2f} / {x['per_frequency']['8000']['beamwidth_hann_deg']:.2f} deg"),
            ("pitch / lambda at 6 / 8 / 9 kHz", lambda x: " / ".join(f"{x['per_frequency'][f]['pitch_over_wavelength']:.2f}" for f in ("6000", "8000", "9000"))),
            ("Grating-lobe-free steering at 6 / 8 / 9 kHz", lambda x: " / ".join(f"{x['per_frequency'][f]['grating_free_steering_deg']:.1f}" for f in ("6000", "8000", "9000")) + " deg"),
            ("Row gain vs isotropic noise at 5 kHz (10 log10 N)", lambda x: f"{x['per_frequency']['5000']['directivity_isotropic_db']:.2f} ({x['per_frequency']['5000']['gain_independent_noise_db']:.2f}) dB"),
            ("Free-field margin at 12 km, 4-6 kHz 197 dB, +25 dB target", lambda x: f"{x['planner_free_field']['margin_ship_12km_db']:+.2f} dB")]
    for label, fn in rows:
        L.append(f"| {label} | {fn(a)} | {fn(b)} |")
    L += ["", "#### Table 2. Every build: band, source, planner (ours; `docs/tasks/face3x40_study.json`)", "",
          "| Build | Family | Band, pulse | Source (rms, model) | Beam at centre, unshaded | Grating-free at top of band | Absorption at centre | Free-field margin 12 km | Deep site ss3 / ss4 / ss5, `large_submerged` | Same, `ship` |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for n, x in B.items():
        c, hi = x["band"]["centre"], x["band"]["high"]
        sites = x.get("planner_sites") or {}

        def deep(cls):
            out = []
            for ss in (3, 4, 5):
                k = next((k for k in sites if k.startswith(f"deep_no_bottom_return__ss{ss}__")), None)
                out.append(_f((sites.get(k) or {}).get(cls, {}).get("margin_db") if k else None, "{:+.1f}"))
            return " / ".join(out)
        L.append(f"| `{n}` | {FAMILY.get(n, '')} | {x['band_hz'][0] / 1e3:g}-{x['band_hz'][1] / 1e3:g} kHz, {x['pulse_s']:g} s | {x['source_level_db_rms']:g} dB, {x['projector_model']} | "
                 f"{c['beamwidth_unshaded_deg']:.2f} deg | {hi['grating_free_steering_deg']:.1f} deg | {x['absorption']['centre']['db_per_km']:.3f} dB/km | "
                 f"{x['planner_free_field']['margin_ship_12km_db']:+.2f} dB | {deep('large_submerged')} dB | {deep('ship')} dB |")
    sites_all = sorted({k for x in B.values() for k in (x.get("planner_sites") or {}) if not k.startswith("deep_no_bottom_return__")})
    if sites_all:
        L += ["", "#### Table 3. The planner at each illustrative site: the best margin at 12 km over own depth, `large_submerged` / `ship` (ours; `depthplan.plan`, its margin-planned own depth)", "",
              "| Site | " + " | ".join(f"`{n}`" for n in B) + " |", "| --- |" + " --- |" * len(B)]
        for site in sites_all:
            cells = []
            for n, x in B.items():
                p = (x.get("planner_sites") or {}).get(site) or {}
                cells.append(f"{_f((p.get('large_submerged') or {}).get('margin_db'), '{:+.1f}')} / {_f((p.get('ship') or {}).get('margin_db'), '{:+.1f}')}")
            L.append(f"| `{site}` | " + " | ".join(cells) + " |")
    L += ["", "#### Table 5. The projector's direct sound at the hydrophones (`buildspec.describe`: a point source, which overstates it for a "
          "vertical-axis ring stack below the rows by an amount not recorded; ours)", "",
          "| Build | Projector (body m: along, out, down) | Nearest hydrophone | Level there (rms) | Over full scale, nearest / farthest | Inputs overloaded |",
          "| --- | --- | --- | --- | --- | --- |"]
    for n, x in B.items():
        dd = x["direct"]
        L.append(f"| `{n}` | {x['projector_m']} | {dd['nearest_m']:.3f} m | {dd['level_db']:.1f} dB | {dd['over_full_scale_db']:+.1f} / {dd['over_full_scale_farthest_db']:+.1f} dB | "
                 f"{dd['hydrophones_overloaded']} of {x['channels']} |")
    L += ["", f"#### Table 4. Measured at the deep site at 12 km through the simulator and the live chain (ours; `{MEASURED_JSON.relative_to(ROOT)}`, job "
          f"`{M['job']}`, tree `{M['tree']}`, seeds {', '.join(str(s) for s in M['seeds_planned'])}, {M['pings_per_run']} pings and {M['target_free_pings_per_run']} target-free pings a seed)", "",
          "Hits are detected pings out of pings over all seeds; the margin is the mean over the detected pings (dB over the chain's threshold); "
          "false: false detections on the target-free pings at the default budget (1e-3 a ping), over all seeds.", "",
          "| Variant | Build, case | Seeds | closing | oblique | crossing | ship | point | False | Every target on half its pings, every seed |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k, v in M["variants"].items():
        if v["status"] != "run":
            L.append(f"| `{k}` | `{v['build']}`, `{v['case']}` | not run | — | — | — | — | — | — | — |")
            continue
        t = v["targets"]
        cells = [f"{t[x]['detected']}/{t[x]['pings']}, {_f(t[x]['margin_db'])}" for x in TARGETS]
        held = all(v["accepted_by_seed"].values())
        L.append(f"| `{k}` | `{v['build']}`, `{v['case']}` | {len(v['seeds'])} | " + " | ".join(cells) +
                 f" | {v['false_detections']} in {v['background_pings']} | {'yes' if held else 'no'} |")
    c = M["control"]
    L += ["", f"Control: the 3 x 32 at the scene's seed against the committed `docs/tasks/doppler_deep12_eval.json` ss3_baseline: "
          f"{'reproduced' if c.get('reproduced') else 'NOT reproduced'} (same detected pings; largest margin difference "
          f"{max(abs(p['difference_db'] or 0.0) for p in c['targets'].values()):.2g} dB, tolerance {c['tolerance_db']:g} dB)." if c.get("targets") else "Control: not run.", "", END]
    return "\n".join(L)


def write_doc(S: dict, M: dict) -> None:
    text = DOC.read_text()
    head, rest = text.split(BEGIN, 1)
    tail = rest.split(END, 1)[1]
    DOC.write_text(head + doc_tables(S, M) + tail)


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
    ap.add_argument("--doc", action="store_true", help="rewrite the generated tables of docs/tasks/FACE_3X40_STUDY.md from the committed JSONs")
    ap.add_argument("--measured", metavar="DIR", help="reduce a deep12 builds run (the job's upload folder) instead; with --json")
    ap.add_argument("--job", help="--measured: the Hugging Face job id(s) the folder came from")
    ap.add_argument("--tree", help="--measured: the tree (commit) the job ran")
    ap.add_argument("--seeds", type=int, nargs="*", default=[SCENE_SEED, 62, 63], help="--measured: the seeds the job ran (61 is the scene's own)")
    ap.add_argument("--note", help="--measured: what the reader must know about the run (e.g. the projector's place it used)")
    a = ap.parse_args(argv)
    if a.doc:
        write_doc(json.loads(STUDY_JSON.read_text()), json.loads(MEASURED_JSON.read_text()))
        print("wrote", DOC.relative_to(ROOT))
        return 0
    if a.measured:
        sys.path.insert(0, str(ROOT / "tools"))
        M = measured(a.measured, a.job, a.tree, tuple(a.seeds), a.note)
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
