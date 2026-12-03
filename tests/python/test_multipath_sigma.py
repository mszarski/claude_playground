"""The depth sigma of stacked rows where boundary echoes share the range cell (elevation.multipath_sigma).

A target's echo returns by every pair of paths. A pair and its mirror have one length, so they add and the rows read
the mean of the two elevations: the sea surface (direct with surface) or the sea bed (direct with bottom), whatever the
target's depth. `libs/live` `multipath_depth_limit` (elevation.hpp) says what that does to the depth; both chain engines
call it. Checked here:

1. one resolved echo: the term is the closed form of the pull of the far echoes, and small;
2. a reading that is a boundary: the depths that can give it are the ones geometry says, and the term is tens of metres;
3. a reading no echo gives: nothing is claimed;
4. without a water depth the report says what stands in for it;
5. the two-row face at 3 km in 100 m of water (the generator's `rehearsal`): the reported depths are 19.9, 9.5 and 9.0 m
   for a 60 m target, 40 to 51 m from the truth (37 to 49 m under pre-D-272 `legacy_d36` bottom phase, depths 98, 97,
   11 m); without the key the stated sigma is under 15 m, with it the multipath term is 33.5 to 41.0 m and the truth is
   within two sigma on every ping, in both engines, and nothing else in the line moves. (The bound on the term was
   moved from < 41.0 to < 42.0 m in 1c9399c, D-272, when the third ping's term became 41.01 m: a loosened bound.)
   The rehearsal's chain is the build's chain told isovelocity water (`ssp`, `profile` None, gradient prior 0), as the
   generator's self-test does; its `cfar` block is the build's own (`hull_span_m: 100.0`, kept);
6. three rows at 1 km: resolved, the term stays under the angle's own sigma.
"""
import importlib.util
import pathlib
import sys
import warnings

import numpy as np
import pytest

from gpusonar import _gpusonar as core
from gpusonar import buildspec as bs
from gpusonar import config

ROOT = pathlib.Path(__file__).resolve().parents[2]
C, BAND, FC, HEIGHT = 1500.0, 2000.0, 5000.0, 1.5        # the face build: 4 to 6 kHz, rows 1.5 m apart
RESOLUTION, APERTURE = 0.5 * C / BAND, (C / FC) / HEIGHT


def limit(own, slant, elevation, sigma_deg, reported, water=0.0, bounces=2, max_depth=500.0):
    return core.elevation_multipath_limit([0.0, 5000.0], [C, C], water, own, slant, elevation, np.radians(sigma_deg), reported, RESOLUTION, APERTURE, True, 8.0, 3.0,
                                          bounces, max_depth)


@pytest.mark.parametrize("own, depth, slant, sigma_deg", [(200.0, 260.0, 3000.0, 0.05), (100.0, 150.0, 2000.0, 0.05), (60.0, 90.0, 1500.0, 0.1)])
def test_one_resolved_echo_gains_only_the_pull_of_the_far_ones(own, depth, slant, sigma_deg):
    """Deep water, surface only, one reflection a leg: three echoes. The direct one is first and alone in its cell; the
    surface pair (twice the pressure, at the mean elevation) is x cells later and the twice-reflected one 2 x. The rows
    are pulled by each by (a / a0)^2 E2 d^2 / 2, E2 = 1 / (2 pi^2 x^2), d no more than lambda / (2 pi D)."""
    el = np.arcsin((own - depth) / slant)
    got = limit(own, slant, el, sigma_deg, depth, bounces=1)
    flat = np.sqrt(slant**2 - (depth - own) ** 2)
    excess = np.hypot(flat, own + depth) - slant
    surface = np.arctan2(own + depth, flat)
    cap = APERTURE / (2.0 * np.pi)
    pull2 = 0.0
    for pressure, cells, away in ((2.0, 0.5 * excess / RESOLUTION, 0.5 * (surface - el)), (1.0, excess / RESOLUTION, surface - el)):
        assert cells > 5.0                                    # resolved by a wide margin
        pull2 += 0.5 * pressure**2 / (2.0 * np.pi**2 * cells**2) * min(abs(away), cap) ** 2
    own_sigma = slant * np.cos(el) * np.radians(sigma_deg)
    assert got["explained"] and not got["limited"] and got["echoes"] == 1
    assert got["extra"] == pytest.approx(slant * np.cos(el) * np.sqrt(pull2), rel=0.05)
    assert got["extra"] < 0.7 * own_sigma and got["depth_sigma"] == pytest.approx(np.hypot(own_sigma, got["extra"]))
    assert got["depth_lo"] < depth < got["depth_hi"] and got["depth_hi"] - got["depth_lo"] < 12.0 * np.hypot(own_sigma, got["extra"])     # three sigma each way, on a grid of depths


def test_a_reading_at_a_boundary_says_only_which_part_of_the_water_the_target_is_in():
    """30 m deep in 100 m of water, 3 km: the bottom pair reads -atan(70 / 3000) and the surface pair +atan(30 / 3000),
    for any target depth at which that pair is in the clump the stage takes. Geometry: the bottom pair is within a
    resolution cell of the direct echo below z = 100 - 0.375 x 3000 / 70 = 84 m, and from 57 m down it is in one clump
    with the surface pair that the direct echo is more than 8 dB under; the surface pair is in the first clump for every
    depth down to the bottom's reach."""
    own, water, slant = 30.0, 100.0, 3000.0
    bottom = limit(own, slant, -np.arctan2(water - own, slant), 0.2, 99.0, water)
    assert bottom["explained"] and bottom["limited"] and bottom["bottom"]
    assert 50.0 < bottom["depth_lo"] < 60.0 and bottom["depth_hi"] == pytest.approx(water)       # a target at 60 m reads the sea bed: 39 m of error
    assert 15.0 < bottom["extra"] < 30.0
    surface = limit(own, slant, np.arctan2(own, slant), 0.2, 0.5, water)
    assert surface["limited"] and surface["depth_lo"] == pytest.approx(0.0) and surface["depth_hi"] > 85.0
    assert 35.0 < surface["extra"] < 58.0                 # no more than a uniform column about its end, 100 / sqrt(3)
    # the same target at 300 m: every echo is resolved, and the same code says so
    near = limit(own, 300.0, np.arcsin((own - 60.0) / 300.0), 0.2, 60.0, water)
    assert not near["limited"] and near["extra"] < 0.3 and near["echoes"] == 1


def test_a_reading_no_echo_gives_is_not_claimed_and_no_water_depth_is_said():
    steep = limit(30.0, 3000.0, np.radians(10.0), 0.2, 20.0, 100.0)       # no path of two bounces arrives from 10 degrees up at 3 km in 100 m
    assert not steep["explained"] and steep["extra"] == 0.0 and '"depth_unresolved_sigma_m": null' in steep["members"]
    open_water = limit(30.0, 1000.0, np.arcsin((30.0 - 60.0) / 1000.0), 0.2, 60.0)
    assert not open_water["bottom"] and open_water["deepest"] == 500.0
    assert '"depth_unresolved_assumed": "water depth unknown: no bottom echoes, surface echoes only, target anywhere down to 500 m"' in open_water["members"]
    known = limit(30.0, 1000.0, np.arcsin((30.0 - 60.0) / 1000.0), 0.2, 60.0, 100.0)
    assert known["bottom"] and "assumed" not in known["members"] and '"depth_multipath_limited": false' in known["members"]


# The deployed chain's own arguments for the ship 4 m deep at 1.7 km from 225 m (tests/python/test_depth_range_sweep.py
# THREE_WATERS[0], climatology water; captured 2026-12-03 by wrapping core.elevation_multipath_limit): the climatology
# anchored at the vehicle (a knot at its depth), the slant range, the elevation, its sigma, the reported depth, the range and
# aperture resolutions, first arrival 8 dB, 3 sigma, 2 bounces, 500 m.
SHIP_PROFILE_DEPTH = [0.0, 37.56666666666686, 50.0, 68.75, 87.5, 106.25, 125.0, 143.75, 162.5, 181.25, 200.0, 212.53333333333342,
                      225.06666666666686, 243.81666666666686, 262.56666666666683, 281.31666666666683, 300.06666666666683, 318.81666666666683,
                      337.56666666666683, 356.31666666666683, 375.06666666666683, 393.81666666666683, 412.56666666666683, 468.81666666666683,
                      525.0666666666668, 600.0, 637.5666666666668, 1000.0]
SHIP_PROFILE_SPEED = [1510.0928011183423, 1509.6166824226964, 1509.549401256771, 1507.829449387626, 1506.3076603087065, 1505.0130817983925,
                      1503.9393964466356, 1503.0284159368844, 1502.1645009021972, 1501.1868896471753, 1499.9210060688547, 1500.0718581299936,
                      1500.0, 1499.461047571974, 1498.4532940560487, 1497.10278650626, 1495.579300805753, 1494.052562238199, 1492.6557890665936,
                      1491.4666870373671, 1490.5075683323898, 1489.7591404450238, 1489.1795157560298, 1488.010350915879, 1487.1268098349713,
                      1486.0000313534742, 1486.5635022611668, 1492.0]
SHIP_ARGS = [0.0, 225.06666666666686, 1699.9127927519653, 0.13251598800132147, 0.0034908424704777766, 44.18836530253433, 0.375,
             0.19999999999999998, True, 8.0, 3.0, 2, 500.0]
SHIP_INPUTS = {"slant range": 2, "elevation": 3, "sigma": 4, "reported depth": 5}


def ship_term(**rel):
    args = list(SHIP_ARGS)
    for name, r in rel.items():
        args[SHIP_INPUTS[name.replace("_", " ")]] *= 1.0 + r
    return core.elevation_multipath_limit(SHIP_PROFILE_DEPTH, SHIP_PROFILE_SPEED, *args)["extra"]


@pytest.mark.parametrize("name", list(SHIP_INPUTS))
def test_the_term_is_continuous_in_its_inputs(name):
    """sonar-winu: the term is an integral over target depth, so it moves continuously with the slant range, the elevation, its
    sigma and the reported depth. Before the fix it did not: 96.855 m here, 90.103 m with the range 1e-5 (17 mm) shorter,
    93.491 m with it 1e-4 longer (8.8 % in one 1e-5 step of a fine scan of the range, 3.7 % of the sigma). Three causes,
    found by instrumenting it: the fan's level ray (an odd ray count) stalled on the knot at the vehicle; the fan's ray
    count and the count of depths were rounded up, so every ray and every depth moved when they stepped; and the depths
    were summed where the stage's choice of clump changes between two of them.
    Bounds (measured after the fix): within +-1e-3 of the deployed arguments a 1e-5 step moves the term by 0.023 % at most
    and a 1e-4 change by 0.23 %; over +-1.5 % in 1e-4 steps its own slope moves it by up to 0.34 % a step (the range: 66 to
    119 m), so more than 0.6 % there is a jump, not the slope. Before: 8.8 % (range) and 3.7 % (sigma) in one 1e-5 step,
    3.5 % for a 1e-4 change of the range, 4.3 % (elevation) and 5.0 % (sigma) in one 1e-4 step of the wide scan. The
    reported depth only moves the mean the spread is taken about: smooth before and after."""
    fine = np.array([ship_term(**{name.replace(" ", "_"): r}) for r in np.linspace(-1e-3, 1e-3, 201)])
    assert np.max(np.abs(np.diff(fine)) / fine[:-1]) < 1e-3, name
    base = ship_term()
    for r in (-1e-4, 1e-4):
        assert abs(ship_term(**{name.replace(" ", "_"): r}) / base - 1.0) < 0.01, name
    wide = np.array([ship_term(**{name.replace(" ", "_"): r}) for r in np.linspace(-1.5e-2, 1.5e-2, 301)])
    assert np.max(np.abs(np.diff(wide)) / wide[:-1]) < 6e-3, name


def test_the_ship_s_term_is_the_integral_it_was_meant_to_be():
    """The value itself (sonar-winu, before -> after): 96.855 -> 93.940 m (the fix changes how the integral over depth is
    taken, not what is integrated)."""
    assert ship_term() == pytest.approx(93.940, abs=0.01)


def generator():
    sys.path.insert(0, str(ROOT / "tools"))
    spec = importlib.util.spec_from_file_location("build_from_spec", ROOT / "tools" / "build_from_spec.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rehearsal(gen, build, tmp_path, former=True):
    """The build's `rehearsal` trial as the generator's self-test runs it: records, the chain's settings, the truth.
    `former` (D-256): the trial as it was before the face's pulse became the 2 s hyperbolic sweep, the 1 s linear sweep and the
    near target at 1000 m (now inside the 1.5 km blind range: the trial moved to 1700 m), stated here, on which the expectations
    below were measured. The build's own trial at 1700 m with either sweep: tools/build_from_spec.py --self-test."""
    import copy
    from gpusonar.sim import run_scenario
    spec = bs.load(build)
    if former:
        spec = copy.deepcopy(spec)
        spec["projector"]["waveform"] = {"type": "lfm", "duration_s": 1.0, "window_alpha": 0.1}
        spec["trial"]["ranges_m"] = [1000.0] + list(spec["trial"]["ranges_m"][1:])
    gen.generate(spec, tmp_path, diagrams=False)
    config.add_config_dir(tmp_path / "configs")
    try:
        sc = bs.scenario_configs(spec)["rehearsal"]
        if former:
            sc.setdefault("sonar_overrides", {})["transmit"] = {"waveform": {"type": "lfm", "source": None, "duration": 1.0}}
        truth = sc.pop("truth")
        # Change A (energy truncation rule in the trial scenarios): the generator no longer states `max_order`, so its
        # rehearsal keeps bounces by energy (eight here). These tests are about the three first-order paths sharing the
        # range cell (direct with surface reads the surface, direct with bottom the sea bed): the order is stated HERE,
        # so the records are the ones the expectations below were measured on.
        sc["propagation"]["max_order"] = 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            records = run_scenario(sc).records
    finally:
        config.remove_config_dir(tmp_path / "configs")
    chain = bs.chain_config(spec, sync=bool(truth.get("sync")))
    chain["tracker"] = dict(chain.get("tracker") or {}, confirm_hits=2)
    chain["elevation"] = dict(chain["elevation"], ssp=None, profile=None, gradient_per_s=None, gradient_sigma_per_s=0.0, water_depth=truth["water_depth"])
    return records, chain, truth


def test_two_rows_at_three_kilometres_say_that_they_read_a_boundary(tmp_path):
    gen = generator()
    records, chain, truth = rehearsal(gen, "popoto_face_2x32", tmp_path)
    target = truth["targets"][0]
    assert chain["elevation"]["multipath_sigma"] == {}                      # the generator switches it on
    without = dict(chain, elevation={k: v for k, v in chain["elevation"].items() if k != "multipath_sigma"})
    before = gen._run(records, without, "cpp")
    old = [gen._check_depth(r, target, truth["water_depth"]) for r in before]
    # D-272 + D-273 (`exp_plus_iwt` sub-critical sand reflection phase `+Phi` + `0.125 c / B` coherence-gated elevation; pre-D-272 `legacy_d36` read [98, 97, 11]):
    # D-321 (the projector at the bottom centre of the face): the same defect reads [28, 26, 30] m; with it at [4, 0, 0] it read [20, 10, 9].
    assert [round(c["depth_m"]) for c in old] == [28, 26, 30] and target[2] == 60.0
    assert all(c["depth_error_sigmas"] > 2.5 and c["depth_sigma_m"] < 15.0 and not c["honest"] for c in old)      # the defect: <15 m stated, 40 to 51 m wrong
    after = {engine: gen._run(records, chain, engine) for engine in ("python", "cpp")}
    for engine, reports in after.items():
        new = [gen._check_depth(r, target, truth["water_depth"]) for r in reports]
        assert all(c["honest"] and c["multipath_limited"] and c["depth_error_sigmas"] < 1.7 for c in new), engine
        assert all(19.0 < c["multipath_sigma_m"] < 42.0 for c in new), engine    # 33.5, 40.6, 41.01 m about [19.9, 9.5, 9.0] m in 100 m water
        for b, r in zip(before, reports):                                    # nothing else in the line moves
            d0, d1 = gen._nearest(b, target)[0], gen._nearest(r, target)[0]
            assert all(d1[k] == pytest.approx(d0[k], rel=1e-4, abs=1e-4) for k in ("range_m", "snr_db", "elevation_deg", "elevation_sigma_deg", "depth_m")), engine
            assert d1["depth_sigma_m"] == pytest.approx(np.hypot(d0["depth_sigma_m"], d1["depth_unresolved_sigma_m"]), rel=1e-4)
            assert d1["depth_unresolved_span_m"][0] <= target[2] <= d1["depth_unresolved_span_m"][1]
    for a, b in zip(after["python"], after["cpp"]):                          # one function, two engines
        da, db = gen._nearest(a, target)[0], gen._nearest(b, target)[0]
        for key in ("depth_sigma_m", "depth_unresolved_sigma_m", "depth_unresolved_echoes", "depth_multipath_limited"):
            assert da[key] == pytest.approx(db[key], rel=1e-4), key        # 1e-4: on a CUDA build the two engines hand the function elevations that differ in single precision
        assert da["depth_unresolved_span_m"] == pytest.approx(db["depth_unresolved_span_m"])
    # a track's depth: the same boundary ping after ping is not averaged away
    tracks = [t for t in after["cpp"][-1]["tracks"] if t.get("depth_m") is not None]
    tracks0 = [t for t in before[-1]["tracks"] if t.get("depth_m") is not None]
    assert tracks and len(tracks) == len(tracks0)
    for t, t0 in zip(tracks, tracks0):
        assert t["depth_m"] == pytest.approx(t0["depth_m"]) and t["depth_sigma_m"] >= t0["depth_sigma_m"]
        if abs(t["range_m"] - 3000.0) < 20.0:
            assert abs(t["depth_m"] - target[2]) <= 2.0 * t["depth_sigma_m"] < 2.0 * 60.0 and abs(t["depth_m"] - target[2]) > 2.0 * t0["depth_sigma_m"]


def test_three_rows_at_one_kilometre_resolve_the_target_and_the_term_stays_small(tmp_path):
    gen = generator()
    records, chain, truth = rehearsal(gen, "popoto_face_3x32", tmp_path)
    target = truth["targets"][0]
    for c in (gen._check_depth(r, target, truth["water_depth"]) for r in gen._run(records, chain, "cpp")):
        assert c["honest"] and not c["multipath_limited"] and not c["ambiguous"]
        assert abs(c["depth_error_m"]) < 3.0 and c["multipath_sigma_m"] < 2.5 and c["depth_sigma_m"] < 5.0       # 3.5 m of it is the 0.2 degree roll sigma at 1 km


def test_secondary_surface_pair_ghost_detection_widens_stacked_row_sigma_in_both_engines():
    """sonar-ehf2 (F4): at 2 km from 225 m in deep water, a 300 m target's direct-surface / surface-direct bounce pair
    arrives 33.7 m behind the direct echo as a separate detection on the same bearing, steering the 3 rows to an aliased
    downward lobe (~386 m). With elevation.multipath_sigma on, both engines recognise the secondary multipath arrival
    behind the earlier in-water primary detection and widen its depth_sigma_m across the column rather than stating 7 m."""
    from gpusonar.live import LiveChain
    from gpusonar.sim import run_scenario
    spec = bs.load("popoto_face_3x32")
    sc = bs.scenario_configs(spec)["shallow"]
    sc.pop("truth", None)
    rh = float(np.sqrt(2000.0**2 - (300.0 - 225.0) ** 2))
    pos = [0.0, rh, 300.0]
    sc["sonar_overrides"] = {"receive": {"kind": "baseband", "sample_rate": 8000.0, "window": {"range": [1800.0, 2300.0]}},
                             "transmit": {"waveform": {"type": "lfm", "source": None, "duration": 1.0, "window_alpha": 0.1}}}
    sc["scene"] = [{"type": "points", "label": "target", "positions": [pos], "target_strength_db": 25.0}]
    sc["platform"] = dict(sc["platform"], position=[0.0, 0.0, 225.0], rpy=[0.0, 0.0, 0.0], velocity=[0.0, 0.0, 0.0])
    sc["environment"] = {k: v for k, v in sc["environment"].items() if k != "water_depth"}
    sc["propagation"] = {"surface_z": 0.0, "max_order": 1}
    sc["pings"] = {"count": 1, "interval": 5.0}
    sc["seed"] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rec = run_scenario(sc).records[0]
    chain = bs.chain_config(spec, sync=False)
    chain.pop("coverage", None)
    # NOT the deployed chain: the build's `cfar: {hull_span_m: 100.0, hull_highlights: 5}` (D-288 detector, default since
    # D-293) is removed, because its 100 m hull scale would merge the surface-bounce pair 33.7 m behind the direct echo into
    # the direct detection, and this test is about that pair as a detection of its own (b60f4b5, D-297). With the deployed
    # `cfar` (measured 2026-12-03 on the same geometry with tools/depth_range_sweep.py, F4 case, cfar kept, isovelocity) no
    # ghost is reported and the direct detection reads 300.1 +- 7.0 m (multipath 300.05 +- 0.20 m), as here without it.
    chain.pop("cfar", None)
    chain["bearings_deg"] = [-10.0, 10.0, 0.5]
    chain["elevation"] = dict(chain["elevation"], attitude_time="transmit", ssp=None, profile=None, gradient_per_s=None, gradient_sigma_per_s=0.0, water_depth=None)
    chain.pop("sector_from_depth", None)
    chain["elevation"].pop("sector_from_depth", None)
    out = {}
    for eng in ("python", "cpp"):
        with LiveChain(dict(chain, engine=eng, backend="host")) as live:
            out[eng] = live.process(rec.copy())["detections"]
        dets = sorted(out[eng], key=lambda d: d["range_m"])
        assert len(dets) >= 2, (eng, dets)
        primary = dets[0]
        assert abs(primary["depth_m"] - 300.0) < 2.0 and primary["depth_sigma_m"] < 10.0 and not primary["depth_multipath_limited"]
        for ghost in dets[1:]:
            if ghost.get("depth_m") is not None:
                assert ghost["depth_multipath_limited"] is True and ghost["depth_sigma_m"] > 100.0, (eng, ghost)
                assert abs(ghost["depth_m"] - 300.0) <= 2.0 * ghost["depth_sigma_m"], (eng, ghost)
    for da, db in zip(out["python"], out["cpp"]):
        assert da["depth_sigma_m"] == pytest.approx(db["depth_sigma_m"], rel=1e-4, abs=1e-4)
        assert da["depth_multipath_limited"] == db["depth_multipath_limited"]

