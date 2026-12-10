"""Rays through the ladder's profile inside the two depth estimators (libs/live raytrace.hpp, multipath_rays.cpp; chain
keys multipath_depth.rays, elevation.ray_method, elevation.profile.ensemble): the rays' pattern against the flat one in
isovelocity water, the profile's sigma against the first-order rule, the explicit reasons where a path does not exist,
truth from an independent ray integration (tools/refraction_depth_study.py) and from Bellhop-simulated pings, and the two
chain engines reporting the same members with everything else unchanged."""

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import multipath_depth as mp
from gpusonar.live import LiveChain
from gpusonar.sim import run_scenario

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import test_multipath_depth as T  # noqa: E402

core = gs.core
ISO = {"depth": [0.0, 5000.0], "speed": [1500.0, 1500.0], "sigma": [0.0, 0.0], "gradient_sigma": 0.0, "rung": "supplied"}
DEEP = {"depth": [0.0, 30.0, 70.0, 1000.0], "speed": [1500.0, 1500.5, 1494.5, 1510.3]}           # the deep illustrative profile
RAYS = dict(mp.cpp_options({}), rays=1)


def test_rays_in_isovelocity_water_are_the_flat_pattern_and_the_flat_depth():
    g = mp.geometry_dict(T.GEOM)
    for rng in (1000.0, 3000.0, 12000.0):
        for z in (40.0, 150.0, 400.0):
            for dt in (0.0, 0.002):
                flat = core.live_multipath_pattern(z, 2.0 * rng / 1500.0 + dt, dict(g, range_m=rng), mp.cpp_options({}))
                rays = core.live_multipath_pattern(z, 2.0 * rng / 1500.0 + dt, dict(g, range_m=rng, profile=ISO), RAYS)
                assert np.allclose(flat[0], rays[0], atol=5e-8)                 # delays: a twentieth of a microsecond
                assert np.allclose(flat[1], rays[1], atol=2e-3)
    rec, origin = T.prepared(T.scenario(225.0, 150.0, 12000.0, ts=28.0))
    slant = float(np.hypot(12000.0, 75.0)) + 1.0
    flat = core.live_multipath_detection(rec, tuple(origin), 0.0, slant, mp.cpp_options(T.KNOWN))
    rays = core.live_multipath_detection(rec, tuple(origin), 0.0, slant, dict(mp.cpp_options(T.KNOWN), rays=1), profile=ISO)
    none = core.live_multipath_detection(rec, tuple(origin), 0.0, slant, dict(mp.cpp_options(T.KNOWN), rays=1))      # no profile handed over: the prior
    assert flat["valid"] and rays["valid"] and none["valid"]
    assert rays["depth"] == pytest.approx(150.0, abs=1.0) and rays["depth"] == pytest.approx(flat["depth"], abs=0.5)
    assert rays["profile_source"] == "supplied" and none["profile_source"] == "prior" and none["depth"] == pytest.approx(rays["depth"], abs=1e-3)
    assert rays["refraction_sigma"] == 0.0 and np.isnan(rays["shadow"][0])                   # the profile is taken as exact; no shadow in this water


def test_the_profiles_sigma_is_the_first_order_rule_under_the_prior():
    """Nothing known of the water: the tilt of the prior through the rays is z r^2 sigma_g / (2 c (z_own + z))."""
    for rng, z, rel in ((1000.0, 150.0, 0.25), (3000.0, 150.0, 0.12), (3000.0, 40.0, 0.12), (6000.0, 150.0, 0.12), (12000.0, 150.0, 0.12)):
        g = dict(mp.geometry_dict(T.GEOM), range_m=rng, profile=dict(ISO, sigma=None, gradient_sigma=0.005))
        got = core.live_multipath_rays(g, RAYS, [z])[0]
        rule = z * rng**2 * 0.005 / (2.0 * 1500.0 * (225.0 + z))        # first order in depth over range: looser at 1 km
        assert got["paths"] == 3 and got["sigma"] == pytest.approx(rule, rel=rel), (rng, z, got["sigma"], rule)


def test_no_direct_path_is_said_and_no_depth_is_given():
    """A vehicle at 50 m in a strong thermocline has no direct path to anything at 6 km: the stage says so instead of
    fitting what arrives; in the same water at 1 km it gives the depth of a direct-path target and names the shadow."""
    from refraction_depth_study import STRONG, family
    depth, speed = family(STRONG, 300.0)
    water = {"depth": list(depth), "speed": list(speed), "sigma": [0.1] * len(depth), "gradient_sigma": 0.05, "rung": "built"}
    opts = dict(mp.cpp_options({"water_depth": 200.0, "max_depth_m": 200.0}), rays=1)
    rec, origin = T.prepared(T.scenario(50.0, 120.0, 6000.0, ts=25.0))
    far = core.live_multipath_detection(rec, tuple(origin), 0.0, float(np.hypot(6000.0, 70.0)) + 1.0, opts, profile=water)
    assert not far["valid"] and far["reason"] == "no_direct_path" and np.isnan(far["depth"]) and far["profile_source"] == "built"
    flat = core.live_multipath_detection(rec, tuple(origin), 0.0, float(np.hypot(6000.0, 70.0)) + 1.0, mp.cpp_options({"water_depth": 200.0, "max_depth_m": 200.0}))
    assert flat["valid"]                                 # what the flat pattern did with the same ping: a depth
    info = core.live_multipath_rays(dict(mp.geometry_dict(T.GEOM), range_m=6000.0, array_depth=50.0, projector_depth=50.0, water_depth=200.0, profile=water), opts,
                                    [float(z) for z in np.linspace(1.0, 199.0, 100)])
    assert not any(i["paths"] & 1 for i in info)


def test_depth_against_the_independent_integration_by_rung():
    """One water of the study (strong thermocline over 1000 m, vehicle at 225 m, target at 150 m, 3 km): through the true
    profile and through one built on a dive both estimators give the true depth; through nothing but the vehicle's own
    sound speed they are tens of metres off and their sigma says so."""
    import refraction_depth_study as S
    name, p, water, own, _ = S.WATERS[4]
    depth, speed = S.family(p, water + 100.0)
    truth = S.true_paths(depth, speed, own, 150.0, water)[3000.0]
    assert truth["direct"] is not None and truth["surface"] is not None
    c_own = float(np.interp(own, depth, speed))
    slant, tau, angle = c_own * truth["direct"][0], 2.0 * (truth["surface"][0] - truth["direct"][0]), truth["direct"][1]
    rungs = S.rungs_of(depth, speed, own, water)
    for label, tol in (("supplied: the true profile", 0.3), ("built: dived through the whole column", 0.5)):
        z, sigma, _, reason = S.multipath_through(rungs[label], own, slant, tau, water)
        assert reason == "" and abs(z - 150.0) < tol and sigma < 5.0, (label, z, sigma)
        assert abs(core.ray_depth_arcs(own, angle, slant, rungs[label]["depth"], rungs[label]["speed"], water) - 150.0) < tol
    w = rungs["prior / local: nothing but the sound speed at the vehicle"]
    z, sigma, ens, _ = S.multipath_through(w, own, slant, tau, water)
    assert 2.0 < abs(z - 150.0) <= 2.0 * sigma and len(ens) >= 8          # off, and owned up to
    ze = core.ray_depth_arcs(own, angle, slant, w["depth"], w["speed"], water)
    se = core.live_profile_depth_sigma(own, angle, slant, w["depth"], w["speed"], [1e9] * len(w["depth"]), S.GRADIENT_SIGMA, water, True)
    assert 10.0 < abs(ze - 150.0) <= 2.0 * se
    assert abs(z - 150.0) < abs(ze - 150.0)                               # the multipath depth is the less sensitive of the two


@pytest.mark.skipif(__import__("gpusonar.sim.bellhop", fromlist=["find_bellhop"]).find_bellhop() is None, reason="Bellhop not available (GPUSONAR_BELLHOP)")
def test_bellhop_ping_through_the_true_profile_and_through_none():
    """A Bellhop-simulated ping at 6 km through the deep profile (target at 150 m): the flat pattern is 19 m off; the
    rays through the true profile are within their sigma; through no profile the answer is the flat one and its sigma
    (the prior's) covers the error."""
    own, target, rng = 225.0, 150.0, 6000.0
    cfg = T.scenario(own, target, rng, ts=18.0)
    cfg["fidelity"] = "eigenray"
    cfg["propagation"] = {"environment": {"depth": 1000.0, "ssp_depth": DEEP["depth"], "ssp_speed": DEEP["speed"], "bottom_speed": 1480.0, "bottom_density": 1.2,
                                          "bottom_attenuation": 1.0},
                          "paths": "bellhop", "frequency": 5000.0, "max_range": 7000.0, "range_step": 50.0, "depth_step": 5.0, "max_arrivals": 8}
    from gpusonar import raytrace
    rec, origin = T.prepared(cfg)
    prof = raytrace.Profile(DEEP["depth"], DEEP["speed"], 1000.0)
    direct = min((e for e in raytrace.eigenrays(prof, own, target, rng) if e.n_surface == 0 and e.n_bottom == 0), key=lambda e: e.time)
    slant = float(rec.environment.sound_speed * direct.time) + 1.0
    opts = dict(mp.cpp_options({"water_depth": 1000.0}), rays=1)
    flat = core.live_multipath_detection(rec, tuple(origin), 0.0, slant, mp.cpp_options(dict(T.KNOWN, water_depth=1000.0)))
    true = core.live_multipath_detection(rec, tuple(origin), 0.0, slant, opts, profile=dict(DEEP, sigma=[0.1] * 4, gradient_sigma=0.05, rung="supplied"))
    none = core.live_multipath_detection(rec, tuple(origin), 0.0, slant, opts)
    assert flat["valid"] and abs(flat["depth"] - target) > 10.0
    assert true["valid"] and abs(true["depth"] - target) < max(2.0 * true["sigma"], 4.0) and true["sigma"] < 10.0
    assert none["valid"] and abs(none["depth"] - target) <= 2.0 * none["sigma"] and none["sigma"] > 50.0


NEW = T.NEW + ("multipath_profile_source", "multipath_searched_m", "multipath_shadow_m", "depth_multipath_ensemble_m", "depth_multipath_ensemble_complete",
               "depth_ensemble_m")


def strip(report):
    out = copy.deepcopy(report)
    for key in ("processing_seconds", "coverage", "profile"):
        out.pop(key, None)
    for item in out["detections"] + out["tracks"]:
        for key in NEW:
            item.pop(key, None)
    return out


def test_one_row_chain_with_rays_on_both_engines_changes_nothing_else():
    """The face row at 225 m, a target at 150 m at 6 km under a flat surface, the water supplied as a profile with the
    ladder on: both engines report the depth through the rays with the rung it rests on; every other member of every
    line is what the chain gave without the keys."""
    records = run_scenario(T.chain_scenario(6000.0, 15.0)).records
    base = {"bearings_deg": [-60.0, 60.0, 0.5], "backend": "host"}
    water = {"ssp": {"depth": [0.0, 2000.0], "speed": [1500.0, 1500.0]}, "profile": {"supplied": {"sigma_m_s": 0.1}}}
    got = {}
    for engine in ("cpp", "python"):
        with LiveChain(dict(base, engine=engine)) as chain:
            plain = chain.run([r.copy() for r in records])
        with LiveChain(dict(base, engine=engine, elevation=water, multipath_depth={"rays": True})) as chain:
            got[engine] = chain.run([r.copy() for r in records])
        for a, b in zip(plain, got[engine]):
            assert strip(a) == strip(b), engine
            assert b["profile"] == {"rung": "supplied"} and "profile" not in a
        for rep in got[engine]:
            d = rep["detections"][0]
            assert d["multipath_profile_source"] == "supplied" and "multipath_shadow_m" not in d
            assert d["depth_multipath_m"] == pytest.approx(150.0, abs=max(3.0 * d["depth_multipath_sigma_m"], 1.0)), (engine, d)
            assert 0.0 < d["depth_multipath_refraction_sigma_m"] < 5.0                # 0.1 m/s over the column, through the rays
        t = got[engine][-1]["tracks"][0]
        assert t["depth_multipath_m"] == pytest.approx(150.0, abs=max(3.0 * t["depth_multipath_sigma_m"], 2.0)) and t["multipath_profile_source"] == "supplied"
    for a, b in zip(got["cpp"], got["python"]):
        for x, y in zip(a["detections"] + a["tracks"], b["detections"] + b["tracks"]):
            assert {k for k in x if k in NEW} == {k for k in y if k in NEW}
            assert x["depth_multipath_m"] == pytest.approx(y["depth_multipath_m"], abs=0.05)
            assert x["depth_multipath_sigma_m"] == pytest.approx(y["depth_multipath_sigma_m"], rel=0.05, abs=0.02)


def test_the_arcs_are_the_default_ray_and_the_stepped_ray_is_selectable_by_name():
    """Change C: `elevation.ray_method` defaults to `arcs` in the Python chain and in the options handed to the C++
    chain; `steps` is still there by name, and anything else is refused."""
    from gpusonar import elevation as elevation_
    from gpusonar.live import cpp_chain_options
    assert elevation_.DEFAULTS["ray_method"] == "arcs"
    assert cpp_chain_options({"elevation": {}})["elevation"]["ray_arcs"] is True
    assert cpp_chain_options({"elevation": {"ray_method": "steps"}})["elevation"]["ray_arcs"] is False
    with pytest.raises(ValueError, match="ray_method"):
        LiveChain({"engine": "python", "backend": "host", "elevation": {"ray_method": "euler"}})
    # the two rays in the deployed gradient prior: the closed form (range^2 g / 2c above the straight line) to 0.1 m by
    # the arcs and to 0.3 m by the stepped ray, 3 km out
    g, own, c0, rng, th = 0.017, 100.0, 1500.0, 3000.0, np.radians(-2.0)
    d, c = [0.0, 6000.0], [c0 - g * own, c0 + g * (6000.0 - own)]
    want = own - rng * np.sin(th) - rng**2 * g / (2.0 * c0)
    assert elevation_.ray_depth(own, th, rng, d, c, method="arcs") == pytest.approx(want, abs=0.1)
    assert elevation_.ray_depth(own, th, rng, d, c, method="steps") == pytest.approx(want, abs=0.3)
    # a ray launched exactly level into water that bends it down: the arcs bend it (r^2 |g| / 2c below), the stepped ray leaves it level
    d, c = [0.0, 6000.0], [c0 + g * own, c0 - g * (6000.0 - own)]
    assert elevation_.ray_depth(own, 0.0, rng, d, c, method="arcs") == pytest.approx(own + rng**2 * g / (2.0 * c0), abs=0.1)
    assert elevation_.ray_depth(own, 0.0, rng, d, c, method="steps") == pytest.approx(own, abs=1.0)


def test_two_rows_arcs_and_ensemble_on_both_engines():
    """Two stacked rows at 6 km with an assumed gradient: the depth by the arcs is the stepped ray's within 2 m and the
    rest of the line is unchanged; with the ensemble every depth also carries the span over its profiles; the engines agree."""
    records = run_scenario(T.chain_scenario(6000.0, 18.0, sonar_rows=2, pings=2)).records
    base = {"bearings_deg": [-60.0, 60.0, 0.5], "backend": "host"}
    el = {"correct_bearing": False, "gradient_per_s": 0.017, "profile": {"ladder": ["local", "prior"]}}
    ens = {"gradients_per_s": [-0.05, 0.017], "extent_m": 100.0}
    out = {}
    for engine in ("cpp", "python"):
        runs = {}
        # change C: `arcs` is the default now, so the stepped ray is asked for by name
        for key, cfg in (("steps", dict(el, ray_method="steps")), ("arcs", dict(el, ray_method="arcs")), ("ensemble", dict(el, ray_method="arcs", profile=dict(el["profile"], ensemble=ens)))):
            with LiveChain(dict(base, engine=engine, elevation=cfg, multipath_depth={"rays": True} if key == "ensemble" else None)) as chain:
                runs[key] = chain.run([r.copy() for r in records])
        # change C: with no `ray_method` the chain traces the arcs, on both engines
        with LiveChain(dict(base, engine=engine, elevation=el)) as chain:
            default = chain.run([r.copy() for r in records])
        timing = ("processing_seconds", "stage_seconds", "timing")
        strip = lambda reports: [{k: v for k, v in r.items() if k not in timing} for r in reports]            # noqa: E731
        assert [r["detections"] for r in strip(default)] == [r["detections"] for r in strip(runs["arcs"])], engine
        assert [r["tracks"] for r in strip(default)] == [r["tracks"] for r in strip(runs["arcs"])], engine
        seen = 0
        for a, b, c in zip(runs["steps"], runs["arcs"], runs["ensemble"]):
            for x, y, z in zip(a["detections"], b["detections"], c["detections"]):
                if x.get("depth_m") is None:
                    continue
                seen += 1
                assert y["depth_m"] == pytest.approx(x["depth_m"], abs=2.0)
                assert {k: v for k, v in x.items() if k not in ("depth_m", "depth_sigma_m", "depth_refraction_sigma_m")} == \
                       {k: v for k, v in y.items() if k not in ("depth_m", "depth_sigma_m", "depth_refraction_sigma_m")}
                lo, hi = z["depth_ensemble_m"]
                assert lo <= z["depth_m"] <= hi and hi - lo > 1.0
                if z.get("depth_multipath_m") is not None:
                    assert z["depth_multipath_ensemble_m"][0] <= z["depth_multipath_m"] <= z["depth_multipath_ensemble_m"][1]
        assert seen >= 1, engine
        out[engine] = runs["ensemble"]
    for a, b in zip(out["cpp"], out["python"]):
        for x, y in zip(a["detections"], b["detections"]):
            assert ("depth_ensemble_m" in x) == ("depth_ensemble_m" in y)
            if "depth_ensemble_m" in x:
                assert x["depth_ensemble_m"] == pytest.approx(y["depth_ensemble_m"], abs=0.5)


# --- leftovers: the bubble law by name, the standalone program, SBL bearings -----------------------------------------------

def test_bubble_loss_comes_from_the_named_law():
    """`surface.bubble_model` evaluates sim/surface.py's law (wind speed and frequency given) into a loss against grazing
    angle for the pattern, flat or through rays."""
    from gpusonar.sim import surface as surface_model
    o = mp.cpp_options({"surface": {"bubble_model": "apl_1994", "wind_speed_m_s": 9.8, "frequency_hz": 5000.0}})
    grazing, loss = surface_model.bubble_loss_table("apl_1994", 9.8, 5000.0, 1500.0)
    assert np.allclose(o["surface_loss_grazing"], grazing) and np.allclose(o["surface_loss_table_db"][5:], loss[5:])
    with pytest.raises(ValueError):
        mp.cpp_options({"surface": {"bubble_model": "apl_1994"}})
    g = mp.geometry_dict(T.GEOM)
    calm = core.live_multipath_pattern(150.0, 16.0, g, mp.cpp_options({}))[1]
    rough = core.live_multipath_pattern(150.0, 16.0, g, o)[1]
    at = float(np.interp(np.arcsin(375.0 / 12000.0), o["surface_loss_grazing"], o["surface_loss_table_db"]))
    assert at > 0.0 and abs(rough[1]) == pytest.approx(abs(calm[1]) * 10.0 ** (-at / 20.0), rel=0.02)
    rays = core.live_multipath_pattern(150.0, 16.0, dict(g, profile=ISO), dict(o, rays=1))[1]
    assert np.allclose(rays, rough, atol=5e-3)


EXE = Path(__file__).resolve().parents[2] / "build" / "bin" / "sonar_live"


@pytest.mark.skipif(not EXE.exists(), reason="build/bin/sonar_live not built")
def test_the_program_takes_the_new_keys(tmp_path):
    """build/bin/sonar_live replays a recording with multipath_depth_rays, the ladder and coverage given as key=value: it
    ends with return code 0 and prints what the Python-wrapped C++ engine prints."""
    import json
    import subprocess

    from gpusonar import buildspec as bs
    from gpusonar import coverage
    d = bs.derive(bs.load("flank_face_1x32"))
    # water_depth_m and bottom: added with the owner's decision that a chain's coverage picture needs its site (a chain
    # without them no longer starts; the last lines check that of the program).
    cov = {"classes": [{"name": "sub", "ts_db": 15.0, "depth_m": [100.0, 200.0]}], "budget": coverage.budget_of(d, 5.0), "water_depth_m": 1000.0,
           "bottom": {"speed": 1650.0, "density": 1.9, "attenuation": 0.8}}
    records = run_scenario(T.chain_scenario(6000.0, 15.0, pings=2)).records
    cfg = {"bearings_deg": [-60.0, 60.0, 0.5], "backend": "host", "engine": "cpp", "multipath_depth": {"rays": True}, "coverage": cov,
           "elevation": {"ssp": {"depth": [0.0, 2000.0], "speed": [1500.0, 1500.0]}, "profile": {"supplied": {"sigma_m_s": 0.1}}}}
    with LiveChain(cfg, recording=str(tmp_path / "rec.h5")) as chain:
        want = chain.run([r.copy() for r in records])
    snr, pd = coverage.pd_table(records[0], {k: v for k, v in cfg.items() if k != "engine"})
    flat = coverage.cpp_options(cov)
    args = ["bearing_first_deg=-60", "bearing_last_deg=60", "bearing_step_deg=0.5", "multipath_depth=1", "multipath_depth_rays=1",
            "elevation_ssp_depth=0,2000", "elevation_ssp_speed=1500,1500", "elevation_profile=1", "elevation_profile_supplied_sigma=0.1", "coverage=1",
            "coverage_pd_snr_db=" + ",".join(repr(v) for v in snr), "coverage_pd_value=" + ",".join(repr(v) for v in pd)]
    args += [f"coverage_{k}={v}" for k, v in flat.items()]
    out = subprocess.run([str(EXE), "--replay", str(tmp_path / "rec.h5"), "--report", str(tmp_path / "rep.jsonl"), *args], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    got = [json.loads(line) for line in (tmp_path / "rep.jsonl").read_text().splitlines()]
    assert len(got) == len(want) == 2
    for a, b in zip(got, want):
        assert a["coverage"] == b["coverage"] and a["profile"] == b["profile"] == {"rung": "supplied"}
        assert a["detections"][0]["depth_multipath_m"] == pytest.approx(b["detections"][0]["depth_multipath_m"], abs=1e-6)
        assert a["detections"][0]["multipath_profile_source"] == "supplied"
        assert a["coverage"]["water_depth_m"] == 1000.0 and a["coverage"]["water_depth_from"] == "site"
    refused = subprocess.run([str(EXE), "--replay", str(tmp_path / "rec.h5"), "--report", str(tmp_path / "rep2.jsonl"), *[x for x in args if not x.startswith("coverage_water_depth=")]],
                             capture_output=True, text=True, timeout=600)
    assert refused.returncode != 0 and "coverage needs the site's water depth and bottom" in refused.stderr and "coverage_water_depth" in refused.stderr


def test_with_sbl_bearings_the_stage_still_gives_the_depth():
    """doa: sbl replaces the map's bearings by SBL's at each range gate (the C++ chain runs it for either engine): the
    detection of the target still carries the depth through the rays."""
    records = run_scenario(T.chain_scenario(6000.0, 15.0, pings=2)).records
    with LiveChain({"bearings_deg": [-60.0, 60.0, 0.5], "backend": "host", "doa": "sbl", "multipath_depth": {"rays": True}}) as chain:
        reps = chain.run([r.copy() for r in records])
    depths = [d["depth_multipath_m"] for rep in reps for d in rep["detections"] if d.get("depth_multipath_m") is not None]
    assert depths and min(abs(z - 150.0) for z in depths) < 2.0, [d for rep in reps for d in rep["detections"]]


# --- findings from the range-dependent waters (tools/ssp_range_study.py) ---------------------------------------------------

def test_a_flagged_depth_can_be_withheld():
    """100 m of water over sand, a target at 70 m, 2 km, no bottom in the pattern: the stage fits the bottom's echoes,
    gives a depth near the bottom with a small sigma and the note bottom_unmodelled. With withhold_flagged it gives no
    depth: the note becomes the reason and the fitted value is kept as a candidate."""
    cfg = T.scenario(50.0, 70.0, 2000.0, ts=0.0, bottom_z=100.0)
    slant = float(np.hypot(2000.0, 20.0)) + 1.0
    rec, origin = T.prepared(cfg)
    shown = core.live_multipath_detection(rec, tuple(origin), 0.0, slant, mp.cpp_options(dict(T.KNOWN, water_depth=100.0)))
    held = core.live_multipath_detection(rec, tuple(origin), 0.0, slant, mp.cpp_options(dict(T.KNOWN, water_depth=100.0, withhold_flagged=True)))
    assert shown["valid"] and shown["reason"] == "bottom_unmodelled" and abs(shown["depth"] - 70.0) > 5.0 * shown["sigma"]     # confidently wrong, flagged
    assert not held["valid"] and held["reason"] == "bottom_unmodelled" and np.isnan(held["depth"]) and held["candidate"] == pytest.approx(shown["depth"])
    assert held["grid"].size == 0                                                    # nothing for a track to add up
    clean = core.live_multipath_detection(rec, tuple(origin), 0.0, slant, mp.cpp_options(dict(T.KNOWN, water_depth=100.0, bottom=T.SAND, withhold_flagged=True)))
    assert (clean["valid"] and abs(clean["depth"] - 70.0) < 1.0) or clean["reason"] == "bottom_order"   # with the bottom in the pattern: the depth, or the other note


def test_shallow_water_through_rays_says_unresolvable_and_which_depths_it_could_have_measured():
    """The test AUV's trial geometry: 10 m deep in 30 m of water, a target at 15 m, 500 m away, 4 to 6 kHz. The surface
    echo is `min_delay_bandwidth` / B = 1.5 ms behind the direct one only from 3 r c / (4 B z_own) = 28.2 m down, and the
    sea bed is at 30 m: the band is 1.8 m thick, and the depth change that moves the surface echo by one resolution cell
    is a third of 28.2 m. No depth can be told from another inside it, and a target at 15 m has merged echoes. The stage
    answered `window` (the grid's whole fringes ran past the sea bed, where the surface delay is NaN, and that sized the
    window); it now says `unresolvable` and the band. In 60 m of water at the same range the band is wide enough and the
    stage goes on to the fit; the flat pattern (no rays) is as it was."""
    own, target, rng, water = 10.0, 15.0, 500.0, 30.0
    slant = float(np.hypot(rng, target - own))
    shallowest = 3.0 * slant * 1500.0 / (4.0 * 2000.0 * own)
    assert shallowest == pytest.approx(28.1, abs=0.1)
    geom = dict(mp.geometry_dict(T.GEOM), range_m=slant, array_depth=own, projector_depth=own, water_depth=water, profile=ISO)
    grid = np.asarray(core.live_multipath_depth_grid(geom, RAYS))
    info = core.live_multipath_rays(geom, RAYS, [float(z) for z in grid])
    assert grid[0] == pytest.approx(shallowest, abs=0.5) and grid[-1] > water and np.isnan(info[-1]["surface_delay"])     # whole fringes: the last depths are under the sea bed
    cfg = T.scenario(own, target, rng, ts=10.0, bottom_z=water)
    rec, origin = T.prepared(cfg)
    from gpusonar.elevation import tx_position
    both = float(origin[2] + tx_position(rec)[2])                                    # the projector hangs a little below the array: 3 r c / (2 B (z_array + z_projector))
    shallowest = 3.0 * (slant + 1.0) * 1500.0 / (2.0 * 2000.0 * both)
    assert 25.0 < shallowest < 28.2
    for extra in ({}, {"withhold_flagged": True}, {"bottom": T.SAND}):
        got = core.live_multipath_detection(rec, tuple(origin), 0.0, slant + 1.0, dict(mp.cpp_options(dict(T.KNOWN, water_depth=water, **extra)), rays=1), profile=ISO)
        assert not got["valid"] and got["reason"] == "unresolvable" and np.isnan(got["depth"]) and np.isnan(got["candidate"]), extra
        lo, hi = got["searched"]
        assert lo == pytest.approx(shallowest, abs=0.5) and lo < hi <= water and hi - lo < shallowest / 3.0
        assert got["grid"].size == 0                                                 # nothing for a track to add up
    flat = core.live_multipath_detection(rec, tuple(origin), 0.0, slant + 1.0, mp.cpp_options(dict(T.KNOWN, water_depth=water)))
    assert flat["reason"] != "unresolvable"                                          # without rays: as before
    deep = core.live_multipath_detection(rec, tuple(origin), 0.0, slant + 1.0, dict(mp.cpp_options(dict(T.KNOWN, water_depth=60.0)), rays=1), profile=ISO)
    assert deep["reason"] not in ("unresolvable", "window") and deep["searched"][1] - deep["searched"][0] > shallowest / 3.0


def test_rays_say_where_sound_can_arrive_from():
    """ray_arrives: in 100 m of water at 2.6 km nothing arrives from 31 degrees below the horizontal with two bounces or
    fewer, and the few degrees about the horizontal do; without a known bottom the steep ray is excluded by depth."""
    d, c = [0.0, 15.0, 35.0, 100.0], [1500.0, 1500.0, 1485.0, 1486.1]
    assert not core.ray_arrives(d, c, 100.0, 30.0, np.radians(-31.0), 2633.0, 2, 500.0)
    assert core.ray_arrives(d, c, 100.0, 30.0, np.radians(1.8), 2633.0, 2, 500.0)
    assert core.ray_arrives(d, c, 100.0, 30.0, np.radians(-31.0), 2633.0, 40, 500.0)          # with enough bounces anything arrives
    assert not core.ray_arrives([0.0, 1.0], [1500.0, 1500.0], 0.0, 30.0, np.radians(-31.0), 2633.0, 2, 500.0)
    assert core.ray_arrives([0.0, 1.0], [1500.0, 1500.0], 0.0, 30.0, np.radians(-5.0), 2633.0, 2, 500.0)


@pytest.mark.skipif(__import__("gpusonar.sim.bellhop", fromlist=["find_bellhop"]).find_bellhop() is None, reason="Bellhop not available (GPUSONAR_BELLHOP)")
def test_three_rows_far_lobe_in_a_deepening_thermocline_is_kept_out_by_the_rays_sector():
    """configs/scenarios/ssp_thermocline_static_trial_3row (target at 2.6 km, 60 m deep; physical arrivals shallow):
    the three unequally spaced rows of the static array have grating lobes a few dB down and several arrivals share the
    cluster. Without elevation.sector_from_rays, the chain takes a steep grating lobe (+16.0 deg under D-272 exp_plus_iwt,
    flagged ambiguous with bearing uncorrected; -31.1 deg under legacy_d36). With elevation.sector_from_rays the search is
    limited to where sound can come from, on both engines: the elevation is an unambiguous shallow arrival (< 8 deg), the
    corrected bearing stays on the cone bearing, and the target is tracked."""
    from gpusonar.config import load_scenario_config, load_yaml
    # 1. Historical default-fan Bellhop run (`n_beams: 0`) where the shallow direct arrival was under-sampled so the steep
    #    +16.0 deg grating lobe beat the physical arrival unless elevation.sector_from_rays gated it out:
    coarse_records = run_scenario(
        load_scenario_config("ssp_thermocline_static_trial_3row", {"propagation": {"paths": "bellhop", "n_beams": 0}})
    ).records
    deploy = load_yaml(str(Path(__file__).resolve().parents[2] / "configs" / "deploy" / "flank_static_3row.yaml"))["chain"]
    # Changed with the owner's decision to switch the key on in every stacked-row deployment file: the shipped file now HAS
    # it, so "the finding" is the shipped chain with the key taken out, and the shipped file itself is one of the fixed runs.
    assert deploy["elevation"]["sector_from_rays"] == {}
    before = copy.deepcopy(deploy)
    before["elevation"].pop("sector_from_rays")
    with LiveChain(dict(before, engine="cpp", backend="host")) as chain:
        shipped = chain.run([r.copy() for r in coarse_records])
    shipped_best = [max(rep["detections"], key=lambda x: x["snr_db"]) for rep in shipped]
    assert all(abs(d["elevation_deg"]) > 15.0 for d in shipped_best)                 # steep grating lobe without sector_from_rays
    got = {}
    for engine in ("cpp", "python"):
        cfg = copy.deepcopy(deploy)
        cfg["elevation"] = dict(cfg["elevation"], sector_from_rays={})
        with LiveChain(dict(cfg, engine=engine, backend="host")) as chain:
            got[engine] = chain.run([r.copy() for r in coarse_records])
        for rep, sb in zip(got[engine], shipped_best):
            d = max(rep["detections"], key=lambda x: x["snr_db"])
            ref_bearing = sb["cone_bearing_deg"] if sb.get("cone_bearing_deg") is not None else sb["bearing_deg"]
            assert abs(d["elevation_deg"]) < 8.0 and not d["elevation_ambiguous"] and d["bearing_deg"] == pytest.approx(ref_bearing, abs=0.3), (engine, d)
        assert any(abs(t["range_m"] - 2613.0) < 40.0 and t["kind"] != "multipath" for t in got[engine][-1]["tracks"]), engine
    for a, b in zip(got["cpp"], got["python"]):
        assert max(a["detections"], key=lambda x: x["snr_db"])["elevation_deg"] == pytest.approx(max(b["detections"], key=lambda x: x["snr_db"])["elevation_deg"], abs=0.3)

    # 2. Shipped converged ssp_thermocline_static_trial_3row (D-361 paths: own, n_beams: 5320): unambiguous shallow
    #    elevation (< 8 deg) across both engines.
    shipped_records = run_scenario(load_scenario_config("ssp_thermocline_static_trial_3row", {"pings": {"count": 1}})).records
    for engine in ("cpp", "python"):
        with LiveChain(dict(deploy, engine=engine, backend="host")) as chain:
            reps = chain.run([r.copy() for r in shipped_records])
        d = max(reps[0]["detections"], key=lambda x: x["snr_db"])
        assert abs(d["elevation_deg"]) < 8.0 and not d["elevation_ambiguous"], (engine, d)


# --- D-366: refracted tier cumulative KMAH caustic counts and gradient-duct cusp regularisation ----------------------------

def test_refracted_cumulative_kmah_caustic_count_and_multiturn_bellhop_phase():
    """D-366 (sonar-qxbw): `refraction.solve` tracks exact integer cumulative KMAH caustic passages `n_caustic` on both
    NumPy and C++ engines (< 1e-12 parity), agreeing with `caustic_passages` interior leg walks across m = 0..5, applying
    (+j)^m in exp(+i omega t) and (-j)^m in legacy_d36, and raising multi-turn sound-channel phase agreement against
    Bellhop (0.5-6 km, up to 6 turns) from 56 % (0/1 kmah) to >= 95 % (measured 425/443 = 95.9 %; own_rays 460/466 = 98.7 %)."""
    from gpusonar.sim import engine as sim_engine
    from gpusonar.sim import own_rays as orr
    from gpusonar.sim import refraction as rf
    from gpusonar.sim.bellhop import OceanEnvironment, find_bellhop, run_bellhop

    z_ch, c_ch = [0.0, 40.0, 200.0], [1504.0, 1496.0, 1512.0]
    bottom = {"speed": 1650.0, "density": 1.9, "attenuation": 0.8}
    prof = rf.LayeredProfile(z_ch, c_ch, 200.0)
    ranges = np.arange(500.0, 6001.0, 100.0)
    rr_grid, zz_grid = np.meshgrid(ranges, [25.0, 40.0, 60.0])
    r_all, zt = rr_grid.ravel(), zz_grid.ravel()

    sol_np = rf.solve_on("numpy", prof, 30.0, zt, r_all, 0, max_turns=6, frequency=12.0e3)
    assert set(sol_np["n_caustic"].tolist()) >= {0, 1, 2, 3, 4, 5}
    walked = rf.caustic_passages(prof, 30.0, np.abs(sol_np["a"]), sol_np["family_d0"], sol_np["family_m"],
                                 zt[sol_np["point"]], k=64)
    walked = np.where(walked % 2 != sol_np["kmah"] % 2, walked + 1, walked)
    assert np.array_equal(sol_np["n_caustic"], walked)

    if sim_engine.HAVE_CPP and hasattr(sim_engine.core, "sim_refracted_solve"):
        sol_cpp = rf.solve_on("cpp", prof, 30.0, zt, r_all, 0, max_turns=6, frequency=12.0e3)
        assert np.array_equal(sol_np["n_caustic"], sol_cpp["n_caustic"])
        assert np.array_equal(sol_np["caustic"], sol_cpp["caustic"])
        assert np.max(np.abs(sol_np["amplitude"] - sol_cpp["amplitude"])) < 1e-12
        assert np.max(np.abs(sol_np["t"] - sol_cpp["t"])) < 1e-12

    for conv, unit in (("exp_plus_iwt", 1j), ("legacy_d36", -1j)):
        prov = rf.RefractedProvider(1500.0, {"depth": z_ch, "speed": c_ch}, bottom_z=200.0, bottom=bottom,
                                    max_order=0, max_turns=6, reflection_phase=conv, engine="numpy")
        es = prov.eigenrays([0.0, 0.0, 30.0], np.column_stack([r_all, np.zeros_like(r_all), zt]))
        sol = prov.last
        for target_m in (0, 1, 2, 3, 4, 5):
            j = int(np.flatnonzero(sol["n_caustic"] == target_m)[0])
            pt = int(sol["point"][j])
            slot = int(np.flatnonzero(np.isclose(es.delay[pt], sol["t"][j], rtol=0.0, atol=1e-12))[0])
            assert es.n_caustic[pt, slot] == target_m
            assert es.amplitude[pt, slot] == pytest.approx(sol["amplitude"][j] * (unit ** (target_m % 4)), rel=1e-12)

    env = OceanEnvironment(depth=200.0, ssp_depth=np.array(z_ch), ssp_speed=np.array(c_ch),
                           bottom_speed=bottom["speed"], bottom_density=bottom["density"],
                           bottom_attenuation=bottom["attenuation"])
    depths = [25.0, 40.0, 60.0]
    oracles = [("own_rays", orr.arrivals(env, 12.0e3, 30.0, np.array(depths), ranges, n_beams=801), 0.97)]
    exe = find_bellhop()
    if exe is not None:
        oracles.append(("bellhop", run_bellhop(env, 12.0e3, 30.0, np.array(depths), ranges, executable=exe), 0.95))

    for name, arr, min_frac in oracles:
        scores = {}
        for corr in (False, True):
            prov = rf.RefractedProvider(1500.0, {"depth": z_ch, "speed": c_ch}, bottom_z=200.0, bottom=bottom,
                                        max_order=0, max_turns=6, caustic_correction=corr)
            agree, n = 0, 0
            for iz, depth in enumerate(depths):
                es = prov.eigenrays([0.0, 0.0, 30.0],
                                    np.column_stack([ranges, np.zeros_like(ranges), np.full_like(ranges, depth)]))
                sol = prov.last
                for ir in range(len(ranges)):
                    for k in np.flatnonzero(es.valid[ir]):
                        same = np.flatnonzero((arr.n_surface[iz][ir] == es.n_surface[ir, k]) & (arr.n_bottom[iz][ir] == 0))
                        if not len(same):
                            continue
                        j = same[np.argmin(np.abs(arr.delay[iz][ir][same] - es.delay[ir, k]))]
                        if abs(arr.delay[iz][ir][j] - es.delay[ir, k]) > 5e-6:
                            continue
                        i = int(np.flatnonzero((sol["point"] == ir) & np.isclose(sol["t"], es.delay[ir, k], rtol=0, atol=1e-12))[0])
                        if sol["caustic"][i]:
                            continue
                        n += 1
                        agree += int(abs(np.degrees(np.angle(es.amplitude[ir, k] / arr.amplitude[iz][ir][j]))) < 20.0)
            scores[corr] = (agree, n)
        assert scores[True][1] > 300, (name, scores)
        assert scores[False][0] < 0.65 * scores[False][1], (name, scores)
        assert scores[True][0] >= min_frac * scores[True][1], (name, scores)


def test_refracted_gradient_duct_cusp_regularization_and_cpp_numpy_parity():
    """D-366 (sonar-ljvs): near-grazing surface gradient duct (1500 to 1530 m/s over 60 m; zs = zt = 10 m, f = 1 kHz)
    forms an A3 Pearcey cusp at R0 = 490.31 m. At R = 500 m three 1-surface-bounce rays coalesce within 0.43 us:
    unregularised geometric optics (`caustic_correction=False`) leaves them unflagged and 15.9 dB above SPARC's
    3.9808e-3 wave-equation amplitude; default catastrophe regularisation flags all three `caustic=True`, brings the
    coherent sum within 1.6 dB of SPARC, leaves R = 300 m unflagged within 0.3 dB, and matches bit-for-bit (< 1e-12)
    between NumPy and C++."""
    from gpusonar.sim import engine as sim_engine
    from gpusonar.sim import refraction as rf

    profile = {"depth": [0.0, 60.0], "speed": [1500.0, 1530.0]}
    bottom = {"speed": 1800.0, "density": 1.8, "attenuation": 0.0}
    ranges = np.array([300.0, 400.0, 500.0])
    pts = np.column_stack([ranges, np.zeros_like(ranges), np.full_like(ranges, 10.0)])
    engines = ("numpy", "cpp") if (sim_engine.HAVE_CPP and hasattr(sim_engine.core, "sim_refracted_solve")) else ("numpy",)

    by_mode = {}
    for corr in (False, True):
        per_eng = {}
        for eng in engines:
            prov = rf.RefractedProvider(1505.0, profile, bottom_z=60.0, bottom=bottom, max_order=2, max_turns=8,
                                        frequency=1000.0, caustic_correction=corr, engine=eng)
            per_eng[eng] = (prov.eigenrays([0.0, 0.0, 10.0], pts), prov.last)
        if len(engines) == 2:
            es_np, sol_np = per_eng["numpy"]
            es_cpp, sol_cpp = per_eng["cpp"]
            assert np.array_equal(sol_np["caustic"], sol_cpp["caustic"])
            assert np.array_equal(sol_np["n_caustic"], sol_cpp["n_caustic"])
            assert np.max(np.abs(sol_np["amplitude"] - sol_cpp["amplitude"])) < 1e-12
            assert np.max(np.abs(es_np.amplitude[es_np.valid] - es_cpp.amplitude[es_cpp.valid])) < 1e-12
        by_mode[corr] = per_eng[engines[0]]

    def ns1_coherent(es, row):
        sel = es.valid[row] & (es.n_surface[row] == 1) & (es.n_bottom[row] == 0)
        val = np.sum(es.amplitude[row, sel] * np.exp(-2j * np.pi * 1000.0 * es.delay[row, sel]))
        return float(np.abs(val)), int(np.sum(sel)), int(np.sum(es.caustic[row, sel]))

    es_old, _ = by_mode[False]
    es_new, _ = by_mode[True]
    amp_old_500, n_500, flag_old_500 = ns1_coherent(es_old, 2)
    amp_new_500, n_500_new, flag_new_500 = ns1_coherent(es_new, 2)
    assert n_500 == n_500_new == 3
    assert flag_old_500 == 0 and flag_new_500 == 3
    assert amp_old_500 > 0.024                                                    # > 15 dB above SPARC (3.9808e-3)
    assert abs(20.0 * np.log10(amp_new_500 / 3.9808e-3)) < 1.6                    # measured +1.48 dB vs SPARC

    amp_old_300, n_300, flag_old_300 = ns1_coherent(es_old, 0)
    amp_new_300, _, flag_new_300 = ns1_coherent(es_new, 0)
    assert n_300 == 1 and flag_old_300 == 0 and flag_new_300 == 0
    assert abs(20.0 * np.log10(amp_new_300 / amp_old_300)) < 0.3


# --- sonar-zbnm (SIM-3): the refracted tier's per-path mesh aspect and curved shadows (sim/perpath.py; the simulator's default since sonar-rwcl) ---

FLS_PROF = {"depth": [0.0, 18.0, 25.0, 60.0], "speed": [1512.0, 1512.3, 1497.3, 1497.0]}   # fls_120k_thermocline's
SONAR = np.array([0.0, 0.0, 24.0])
F_PP = 120.0e+3


def _refracted(engine="numpy"):
    from gpusonar.sim.refraction import RefractedProvider
    return RefractedProvider(1497.3, FLS_PROF, bottom_z=60.0, bottom={"sediment": "medium_sand"}, max_order=1,
                             frequency=F_PP, engine=engine)


def _plate_scene(centre, normal):
    from gpusonar.sim.scene import build_scene
    item = {"type": "mesh", "label": "plate", "primitive": "plate", "lx": 0.6, "ly": 0.6, "normal": list(normal),
            "origin": list(centre), "reflection": 1.0, "max_edge_m": 0.05, "cast_shadow": False}
    return build_scene([item], np.random.default_rng(0))


def _echo(points, amps, sensor, c):
    """Coherent monostatic echo of a set of scatterers seen from `sensor` (free field)."""
    k = 2.0 * np.pi * F_PP / c
    return complex(np.sum(amps * np.exp(-2j * k * np.linalg.norm(points - sensor, axis=1))))


@pytest.mark.parametrize("family", ["direct", "surface"])
def test_refracted_mesh_glint_at_the_snell_arrival_is_the_rotated_free_field_one(family):
    """A 0.6 m square plate (PO mesh, 120 kHz) above the thermocline at 100 m, turned to face back along the Snell-
    refracted arrival of one leg family of the refracted tier (the direct leg, or the surface-reflected one), the sonar
    below the thermocline. With the per-path aspect (perpath.pair_amplitudes on the refracted tier, opt-in) the glint of
    that family's pair is the free-field PO glint of the same plate facing a sensor straight down its normal at the
    leg's travel-time distance (the geometry rotated rigidly): within 0.1 dB (the playbook's bound). The straight-line
    aspect (the plate seen from the sonar itself) is far below it: the leg arrives several degrees off the straight
    line and the plate's lobe is about 1 degree wide. Measured: direct leg 0.57 deg off the straight line, glint
    -0.0001 dB from the rotated free field, the straight-line aspect -19.9 dB; surface leg 26.6 deg off, -0.0000 dB,
    -53.5 dB."""
    from gpusonar.sim import perpath
    from gpusonar.sim.targets import PingContext
    prov = _refracted()
    target = np.array([100.0, 0.0, 10.0])
    es = prov.eigenrays(SONAR, target[None, :])
    want = (0, 0) if family == "direct" else (1, 0)
    js = [j for j in range(es.n_rays) if es.valid[0, j] and (es.n_surface[0, j], es.n_bottom[0, j]) == want]
    assert js, "the leg family exists"
    j = js[0]
    arr = es.arrival[0, j]
    dist = es.sound_speed * es.delay[0, j]
    straight = (SONAR - target) / np.linalg.norm(SONAR - target)
    off = np.degrees(np.arccos(np.clip(np.dot(-arr, straight), -1.0, 1.0)))
    assert off > (0.5 if family == "direct" else 2.0), off   # the leg arrives off the straight line (0.57, 9.6 deg)
    scene = _plate_scene(target, -arr)
    pts, amps, vel = scene.evaluate(0.0, SONAR, SONAR, frequency=F_PP, sound_speed=prov.sound_speed)
    out = back = prov.eigenrays(SONAR, pts)
    amp3 = perpath.pair_amplitudes(scene, 0.0, SONAR, SONAR, pts, amps, out, back, frequency=F_PP,
                                   sound_speed=prov.sound_speed, straight=amps)
    rep = int(np.argmin(np.linalg.norm(pts - pts.mean(axis=0), axis=1)))
    co = perpath.leg_class(out)[rep]
    cls = (0 if arr[2] > 0 else 1) if family == "direct" else 2
    jj = int(np.flatnonzero(co == cls)[0])
    virt = pts[rep] - out.sound_speed * out.delay[rep, jj] * out.arrival[rep, jj]
    got = abs(_echo(pts, amp3[:, jj, jj], virt, prov.sound_speed))
    # the rotated free field: the same plate facing a sensor straight along its normal at the leg's distance
    ff_scene = _plate_scene(target, straight)
    ff_sensor = target + dist * straight
    fp, fa, _ = ff_scene.evaluate(0.0, ff_sensor, ff_sensor, frequency=F_PP, sound_speed=prov.sound_speed)
    ref = abs(_echo(fp, fa, ff_sensor, prov.sound_speed))
    assert abs(20.0 * np.log10(got / ref)) < 0.1, (got, ref)
    seen_straight = abs(_echo(pts, amps, SONAR, prov.sound_speed))
    assert 20.0 * np.log10(seen_straight / ref) < -10.0, (seen_straight, ref)
    _ = PingContext


@pytest.mark.parametrize("engine", ["numpy", "cpp"])
def test_refracted_curved_shadows_per_leg_and_opt_in(engine):
    """Shadows along each leg's own curved polyline (perpath.refracted_ray_paths, every ray, not only the earliest): a
    sphere on the curved direct leg (half-way along it, where the arc is about a metre off the straight chord) hides the
    direct legs and keeps the surface-reflected ones; the same sphere on the straight chord instead hides nothing of the
    direct leg. And the module takes the refracted tier only when asked (`applies(..., refracted=True)`)."""
    from gpusonar.sim import perpath
    from gpusonar.sim import engine as sim_engine
    from gpusonar.sim.scene import Scene
    if engine == "cpp":
        try:
            sim_engine.resolve("cpp")
        except sim_engine.EngineUnavailable as exc:
            pytest.skip(str(exc))
    prov = _refracted(engine)
    target = np.array([[150.0, 0.0, 8.0]])
    poly, have = perpath.refracted_ray_paths(prov, SONAR, target)
    es = prov.eigenrays(SONAR, target)
    j_dir = int(np.flatnonzero(es.valid[0] & (es.n_surface[0] == 0) & (es.n_bottom[0] == 0))[0])
    j_srf = int(np.flatnonzero(es.valid[0] & (es.n_surface[0] == 1) & (es.n_bottom[0] == 0))[0])
    assert have[0, j_dir] and have[0, j_srf]
    assert np.allclose(poly[0, j_dir, 0], SONAR) and np.allclose(poly[0, j_dir, -1], target[0])
    mid = poly[0, j_dir, poly.shape[2] // 2]
    chord = SONAR + (target[0] - SONAR) * (mid[0] / target[0, 0])
    sep = float(np.linalg.norm(mid - chord))
    assert sep > 0.6, sep                                     # the arc leaves the chord: the test can tell them apart
    r = 0.4 * sep
    for centre, direct_hidden in ((mid, True), (chord, False)):
        scene = Scene()
        scene.add_points(target, 1.0, label="t")
        scene.occluders.append(("sphere", tuple(centre), r))
        vis = perpath.leg_visible(scene, es, SONAR, target, None, prov)
        assert vis[0, j_dir] == (not direct_hidden), (centre, vis)
        assert vis[0, j_srf]
    scene = Scene()
    scene.add_points(target, 1.0, label="t")
    scene.occluders.append(("sphere", tuple(mid), r))
    assert not perpath.applies(prov, scene) and perpath.applies(prov, scene, refracted=True)
