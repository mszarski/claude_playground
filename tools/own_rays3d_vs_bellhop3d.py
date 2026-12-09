#!/usr/bin/env python3
"""Our own 3-D tracer (`propagation.paths: own3d`, sim/own_rays3d.py; sonar-0r95) against Bellhop3D on the
`eigenray3d` scenarios and on a wedge. Bellhop3D (GPL-3) is run as a separate program through our wrapper
(sim/bellhop3d.py): a black box, never read.

    tools/own_rays3d_vs_bellhop3d.py [--scenarios a,b] [--wedge] [--own-only] [--out FILE.json]
                                     [--own3d-alpha N] [--own3d-beta N]

Scenes: each scenario's `eigenray3d` provider is built as sim/simulator.py builds it (`make_provider` on the resolved
`propagation`), once as shipped (Bellhop3D, `paths: bellhop3d`) and once with `paths: own3d` (the keys of Bellhop3D's
run dropped). For every target point (the first position of each scene item) the one-way level from the platform
through each provider (incoherent and coherent sums of the eigenrays the tier keeps, dB re 1 m; a two-way echo moves
by about twice), the delay of the strongest arrival and the energy-weighted mean delay, the arrival count, the
arrivals matched one by one (Bellhop3D's within 10 dB of its strongest against ours of the same bounce counts and
nearest delay: delay and level differences, the share within a tenth of a period and 1 dB), and the seconds each
provider took. Sorted worst first (largest |incoherent own minus Bellhop3D|).

Wedge (`--wedge`; ours, illustrative): isovelocity water, a bed sloping 0.05 (2.86 degrees) up towards the north,
200 m deep at the source (100 m deep), a sand half-space, 1 kHz; receivers 30 m deep along the slope (bearing 90
degrees) and 10 degrees either side, 1 to 6 km. Incoherent levels: Bellhop3D's TL run ('I', hat beams) in its 3-D
mode and in its N x 2-D mode, against ours in 3-D (own3d) and in N x 2-D (the 2-D own tracer, sim/own_rays.py, on
each bearing's bed profile); and Bellhop3D's semi-coherent ('S') and coherent ('C') 3-D runs against ours (`field`). Nothing here changes a scenario.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
import warnings

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

SCENES = ("flank_level_3d", "flank_bank_3d", "flank_ridge_3d", "flank_canyon_3d", "flank_seamount_3d",
          "flank_seamount_3d_opening")
BELLHOP3D_ONLY = ("n_alpha", "n_beta", "grid_step", "max_file_mb", "timeout", "tl_run_type")


def build(name, paths, own_kw=None):
    """(provider, platform position, target points [K, 3], labels, frequency) as sim/simulator.py builds them."""
    from gpusonar import acoustics
    from gpusonar import environment as site
    from gpusonar.config import load_scenario_config
    from gpusonar.sim.propagation import make_provider
    from gpusonar.sonar import SonarModel
    cfg = acoustics.resolve_sea_state(load_scenario_config(name, None, expand=False))
    sonar = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))
    env = site.resolve(cfg.get("environment"), strict=True)
    cfg = site.apply_to_scenario(cfg, env, sonar)
    prop = dict(cfg["propagation"])
    prop["paths"] = paths
    if paths == "own3d":
        for key in BELLHOP3D_ONLY:
            prop.pop(key, None)
        prop.update(own_kw or {})
    prov = make_provider(cfg["fidelity"], env["sound_speed"], prop)
    items = [i for i in cfg.get("scene") or [] if i.get("positions")]
    pts = np.array([i["positions"][0] for i in items], dtype=float)
    return prov, np.asarray(cfg["platform"]["position"], dtype=float), pts, [i.get("label", "") for i in items], prov.frequency


def levels(es, f):
    out = []
    for i in range(es.delay.shape[0]):
        v = es.valid[i]
        a, t = es.amplitude[i][v], es.delay[i][v]
        p = np.abs(a) ** 2
        out.append({"incoherent_db": 10 * math.log10(max(float(p.sum()), 1e-300)),
                    "coherent_db": 20 * math.log10(max(abs(complex(np.sum(a * np.exp(-2j * np.pi * f * t)))), 1e-300)),
                    "strongest_delay_s": float(t[np.argmax(p)]) if len(t) else None,
                    "mean_delay_s": float(np.sum(p * t) / p.sum()) if len(t) else None, "arrivals": int(v.sum())})
    return out


def matched(es_o, es_b, f, floor_db=10.0):
    """Per target: Bellhop3D's arrivals within `floor_db` of its strongest, each matched to our arrival of the same
    surface and bottom bounce counts with the nearest delay: |delay| (s) and |level| (dB) at the 50th and 95th
    percentiles, and the share matched within a tenth of a period and 1 dB."""
    rows = []
    for i in range(es_b.delay.shape[0]):
        vb, vo = es_b.valid[i], es_o.valid[i]
        ab, tb, sb, bb = es_b.amplitude[i][vb], es_b.delay[i][vb], es_b.n_surface[i][vb], es_b.n_bottom[i][vb]
        ao, to, so, bo = es_o.amplitude[i][vo], es_o.delay[i][vo], es_o.n_surface[i][vo], es_o.n_bottom[i][vo]
        dt, dl, ok = [], [], 0
        if len(ab):
            for k in np.flatnonzero(np.abs(ab) >= 10 ** (-floor_db / 20) * np.abs(ab).max()):
                m = (so == sb[k]) & (bo == bb[k])
                if not m.any():
                    dt.append(np.inf)
                    dl.append(np.inf)
                    continue
                j = np.flatnonzero(m)[np.argmin(np.abs(to[m] - tb[k]))]
                dt.append(abs(to[j] - tb[k]))
                dl.append(abs(20 * math.log10(abs(ao[j]) / abs(ab[k]))))
                ok += int(dt[-1] <= 0.1 / f and dl[-1] <= 1.0)
        pc = lambda v, q: None if not v else float(np.percentile(v, q))           # noqa: E731
        rows.append({"compared": len(dt), "share_within_tenth_period_and_1db": (ok / len(dt)) if dt else None,
                     "delay_s_p50": pc(dt, 50), "delay_s_p95": pc(dt, 95), "level_db_p50": pc(dl, 50), "level_db_p95": pc(dl, 95)})
    return rows


def scene(name, own_kw, own_only=False):
    row = {"scenario": name}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        o, src, pts, labels, f = build(name, "own3d", own_kw)
        t0 = time.perf_counter()
        es_o = o.eigenrays(src, pts)
        lo = levels(es_o, f)
        row["own3d_seconds"] = time.perf_counter() - t0
        row["own3d_rays"] = sum(r.get("rays", 0) for r in o.runs)
        if not own_only:
            b, *_ = build(name, "bellhop3d")
            t0 = time.perf_counter()
            es_b = b.eigenrays(src, pts)
            lb = levels(es_b, f)
            mt = matched(es_o, es_b, f)
            row["bellhop3d_seconds"] = time.perf_counter() - t0
            row["bellhop3d_energy_correction_db"] = b.energy_correction_db
    row["targets"] = []
    for k, lab in enumerate(labels):
        t = {"label": lab, "point": pts[k].tolist(), "own3d": lo[k]}
        if not own_only:
            t["bellhop3d"] = lb[k]
            t["matched_arrivals"] = mt[k]
            t["incoherent_own_minus_bellhop3d_db"] = lo[k]["incoherent_db"] - lb[k]["incoherent_db"]
            t["coherent_own_minus_bellhop3d_db"] = lo[k]["coherent_db"] - lb[k]["coherent_db"]
            if lo[k]["strongest_delay_s"] is not None and lb[k]["strongest_delay_s"] is not None:
                t["strongest_delay_own_minus_bellhop3d_s"] = lo[k]["strongest_delay_s"] - lb[k]["strongest_delay_s"]
                t["mean_delay_own_minus_bellhop3d_s"] = lo[k]["mean_delay_s"] - lb[k]["mean_delay_s"]
        row["targets"].append(t)
    if not own_only:
        row["worst_incoherent_db"] = max(abs(t["incoherent_own_minus_bellhop3d_db"]) for t in row["targets"])
    return row


# --- the wedge -------------------------------------------------------------------------------------------------------

WEDGE = {"slope": 0.05, "depth": 200.0, "source_depth": 100.0, "receiver_depth": 30.0, "frequency": 1000.0,
         "bearings": [80.0, 90.0, 100.0], "ranges": [1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0]}


def wedge(own_kw, own_only=False):
    """Incoherent levels over the wedge (module docstring); per bearing and range: Bellhop3D 3-D and N x 2-D (TL runs),
    own3d, own N x 2-D."""
    import tempfile
    from gpusonar.sim import bellhop3d as b3
    from gpusonar.sim import own_rays as orr
    from gpusonar.sim import own_rays3d as o3
    from gpusonar.sim.bathymetry import plane
    from gpusonar.sim.bellhop import OceanEnvironment
    w = WEDGE
    env = OceanEnvironment(depth=w["depth"], sound_speed=1500.0, bottom_speed=1600.0, bottom_density=1.8, bottom_attenuation=0.5)
    bed = plane(w["depth"], (-w["slope"], 0.0), (0.0, 0.0))            # shallower to the north
    rr, brg, zr, f = np.array(w["ranges"]), np.array(w["bearings"]), w["receiver_depth"], w["frequency"]
    out = {"setup": w}
    t0 = time.perf_counter()
    tr = o3.trace3d(env, f, (0.0, 0.0, w["source_depth"]), rr, bathymetry=bed, angles=(-30.0, 30.0),
                    n_alpha=own_kw.get("own3d_alpha", 241), beta_deg=(30.0, 150.0), n_beta=own_kw.get("own3d_beta", 241))
    a3 = o3.arrivals3d(tr, brg, [zr])
    out["own3d_seconds"] = time.perf_counter() - t0
    own3d = [[10 * math.log10(max(float(np.sum(np.abs(a3.amplitude[(ib, 0, ir)]) ** 2)), 1e-300)) for ir in range(len(rr))]
             for ib in range(len(brg))]
    for kind in ("C", "S"):
        p = o3.field(a3, kind, w["source_depth"], tr["c_source"])[:, 0, :]
        out[f"own3d_{kind}_db"] = (20 * np.log10(np.maximum(p, 1e-300))).tolist()
    nx2d = []
    for b in brg:
        r = np.arange(0.0, rr.max() * 1.05 + 200.0, 10.0)
        prof = np.c_[r, bed.depth(r * math.cos(math.radians(b)), r * math.sin(math.radians(b)))].tolist()
        e2 = OceanEnvironment(depth=float(max(p[1] for p in prof)), sound_speed=1500.0, bottom_speed=1600.0,
                              bottom_density=1.8, bottom_attenuation=0.5, bathymetry=prof)
        a2 = orr.arrivals(e2, f, w["source_depth"], [zr], rr, 0, (-30.0, 30.0), construction="pair", tube="pair")
        nx2d.append([10 * math.log10(max(float(np.sum(np.abs(a2.amplitude[0][ir]) ** 2)), 1e-300)) for ir in range(len(rr))])
    out["own3d_db"], out["own_nx2d_db"] = own3d, nx2d
    if not own_only:
        exe = b3.find_bellhop3d()
        if exe is None:
            raise SystemExit("Bellhop3D not found (GPUSONAR_BELLHOP3D)")
        reach = rr.max() * 1.05 + 300.0
        gx = np.arange(-reach, reach + 1.0, 25.0)
        z, c = env.profile()
        deepest = float(bed.depth(np.array([-reach]), np.array([0.0]))[0])
        z, c = np.r_[z, deepest], np.r_[c, c[-1]]
        for mode, kind in (("3", "I"), ("2", "I"), ("3", "S"), ("3", "C")):
            with tempfile.TemporaryDirectory(prefix="gpusonar_w3d_") as tmp:
                b3.write_bty3d(f"{tmp}/run.bty", lambda x, y: bed.depth(x, y), gx, gx)
                b3.write_env3d(f"{tmp}/run.env", frequency=f, profile=(z, c), depth=deepest,
                               bottom=(1600.0, 1.8, 0.5), source_depth=w["source_depth"], receiver_depths=[zr], ranges=rr,
                               bearings_deg=brg, run_type=kind, mode=mode, n_alpha=481, alpha_deg=(-30.0, 30.0),
                               n_beta=241, beta_deg=(30.0, 150.0), box_km=(reach / 1000.0, reach / 1000.0), beam="G")
                t0 = time.perf_counter()
                b3._run(exe, tmp, 3600.0)
                tl = b3._read_tl(f"{tmp}/run.shd")
                tag = f"mode{mode}" if kind == "I" else f"mode{mode}_{kind}"
                out[f"bellhop3d_{tag}_seconds"] = time.perf_counter() - t0
                out[f"bellhop3d_{tag}_db"] = (20 * np.log10(np.maximum(tl[:, 0, :], 1e-300))).tolist()
        d3 = np.array(own3d) - np.array(out["bellhop3d_mode3_db"])
        d2 = np.array(nx2d) - np.array(out["bellhop3d_mode2_db"])
        out["own3d_minus_bellhop3d_db"] = d3.tolist()
        out["own_nx2d_minus_bellhop3d_nx2d_db"] = d2.tolist()
        out["horizontal_refraction_own_db"] = (np.array(own3d) - np.array(nx2d)).tolist()
        out["horizontal_refraction_bellhop3d_db"] = (np.array(out["bellhop3d_mode3_db"]) - np.array(out["bellhop3d_mode2_db"])).tolist()
        for kind in ("S", "C"):
            out[f"own3d_minus_bellhop3d_{kind}_db"] = (np.array(out[f"own3d_{kind}_db"]) - np.array(out[f"bellhop3d_mode3_{kind}_db"])).tolist()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", default=",".join(SCENES), help="comma-separated eigenray3d scenarios (default: the six)")
    ap.add_argument("--wedge", action="store_true", help="also the wedge, in Bellhop3D's 3-D and N x 2-D modes")
    ap.add_argument("--no-scenes", action="store_true", help="skip the scenarios (with --wedge: the wedge only)")
    ap.add_argument("--own-only", action="store_true", help="run only our tracer (no Bellhop3D)")
    ap.add_argument("--own3d-alpha", type=int, default=None, help="own3d_alpha for our runs (default: the provider's)")
    ap.add_argument("--own3d-beta", type=int, default=None, help="own3d_beta for our runs (default: the provider's)")
    ap.add_argument("--out", default=None, help="write the JSON here (default: print it)")
    a = ap.parse_args(argv)
    own_kw = {k: v for k, v in (("own3d_alpha", a.own3d_alpha), ("own3d_beta", a.own3d_beta)) if v is not None}
    result = {"scenes": [], "own_kw": own_kw}
    if not a.no_scenes:
        for name in [s for s in a.scenarios.split(",") if s]:
            row = scene(name, own_kw, a.own_only)
            result["scenes"].append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "targets"}), file=sys.stderr, flush=True)
        if not a.own_only:
            result["scenes"].sort(key=lambda r: -r["worst_incoherent_db"])
    if a.wedge:
        result["wedge"] = wedge(own_kw, a.own_only)
    text = json.dumps(result, indent=1)
    if a.out:
        pathlib.Path(a.out).write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
