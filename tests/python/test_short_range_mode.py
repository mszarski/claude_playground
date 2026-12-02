"""The short-range mode (opt-in; docs/design/short_range_mode.md): the long-range sonar's 2 s hyperbolic sweep (D-256), blind
inside c T / 2 = 1.5 km, alternating with the same sweep cut short, on a schedule stated in the sonar's `short_range` block.

Held here: the schedule; the short pings' sonar (the same sweep, level, band and array: only the length and the window
differ); the records of each kind (each carries its own replica and window: no record field is added); the long pings of a
run with the mode are the pings of a run without it at the same transmit times; the refusals; both live-chain engines on the
mixed stream (one tracker fed by both kinds, the detector planned for each ping's own pulse, the same report in both); the
blind range (without the mode the near target is not seen); the hand-over (a mover crossing 1.5 km is one track); and the
stacked rows' elevation on the short pings at about 1 km. Ours."""

import copy
import json

import numpy as np
import pytest

import gpusonar as gs
from gpusonar.config import load_scenario_config
from gpusonar.live import LiveChain
from gpusonar.sim.scene import Scene
from gpusonar.sim.simulator import make_pose, run_scenario, simulate_ping
from gpusonar.sonar import SonarModel, ping_schedule, short_range_block, short_range_config, window_end_s

core = gs.core
SCENE = "popoto_short_range_mode"
SHIP, NEAR, CROSSING = (400.0, 12000.0), (-150.0, 800.0), (0.0, 1300.0)    # the scene's targets at t = 0 (x, y); the ship at -6 m/s in x
SR = {"waveform": {"duration": 0.25}, "window": {"range": [190.0, 3000.0]}, "every": 1, "interval_s": 4.3}


def scene_config(short_range=True, **pings):
    sc = load_scenario_config(SCENE, expand=False)
    if not short_range:
        sc["sonar_overrides"]["short_range"] = None
    sc["pings"].update(pings)
    return sc


@pytest.fixture(scope="module")
def mixed():
    return run_scenario(scene_config())


@pytest.fixture(scope="module")
def alone(mixed):
    """The baseline alone: the same scene without the block, its pings at the long pings' times of `mixed`."""
    sc = load_scenario_config(SCENE, expand=False)
    cycle = sc["pings"]["interval"] + sc["sonar_overrides"]["short_range"]["interval_s"]
    return run_scenario(scene_config(short_range=False, count=mixed.kinds.count("long"), interval=cycle))


def chain_run(records, engine, cfg=None):
    with LiveChain(dict(cfg or {}, engine=engine)) as chain:
        return [chain.process(r.copy()) for r in records]


@pytest.fixture(scope="module")
def reports(mixed):
    return {engine: chain_run(mixed.records, engine) for engine in ("python", "cpp")}


@pytest.fixture(scope="module")
def alone_reports(alone):
    return {engine: chain_run(alone.records, engine) for engine in ("python", "cpp")}


def near(xy, report_item, tol):
    return np.hypot(report_item["x"] - xy[0], report_item["y"] - xy[1]) < tol


def at_range(dets, r, tol):
    return [d for d in dets if abs(d["range_m"] - r) < tol]


# --- the schedule and the short pings' sonar -----------------------------------------------------------------------

def test_without_the_block_every_ping_is_long_and_evenly_spaced():
    assert ping_schedule(4, 19.0, None) == [("long", 0.0), ("long", 19.0), ("long", 38.0), ("long", 57.0)]
    assert short_range_block(SonarModel.load("popoto_long_range").config) is None       # the shipped sonar has no short pings


def test_the_schedule_alternates_and_the_short_ping_takes_its_own_interval():
    got = ping_schedule(5, 19.0, SR)
    assert [k for k, _ in got] == ["long", "short", "long", "short", "long"]
    assert [t for _, t in got] == pytest.approx([0.0, 19.0, 23.3, 42.3, 46.6])
    got = ping_schedule(6, 19.0, dict(SR, every=2))                                    # one short ping after every two long ones
    assert [k for k, _ in got] == ["long", "long", "short", "long", "long", "short"]
    assert [t for _, t in got] == pytest.approx([0.0, 19.0, 38.0, 42.3, 61.3, 80.3])


@pytest.mark.parametrize("block, words", [({"window": {"range": [190.0, 3000.0]}}, "interval_s must be given"),
                                          ({"interval_s": 4.0}, "window must be given"),
                                          (dict(SR, every=0), "every"),
                                          (dict(SR, interval_s=0.0), "positive"),
                                          (dict(SR, pulse=0.1), "unknown key")])
def test_the_block_is_checked_by_name(block, words):
    with pytest.raises(ValueError, match=words):
        short_range_block({"short_range": block})


def test_the_short_pings_sonar_is_the_same_sweep_cut_short():
    sc = load_scenario_config(SCENE, expand=False)
    long = SonarModel.load(sc["sonar"], sc["sonar_overrides"])
    short = SonarModel.from_config(short_range_config(long.config))
    lw, sw = long.waveform_config, short.waveform_config
    assert (sw["type"], sw["f_start"], sw["f_stop"]) == (lw["type"], lw["f_start"], lw["f_stop"]) == ("hfm", 4000.0, 6000.0)
    assert (lw["duration"], sw["duration"]) == (2.0, 0.25)
    assert short.source_level_db_rms == long.source_level_db_rms == 197.0                # the same drive: the energy falls with the length
    assert long.source_energy_db - short.source_energy_db == pytest.approx(10.0 * np.log10(2.0 / 0.25), abs=0.05)
    assert np.array_equal(short.positions, long.positions) and "short_range" not in short.config
    c = 1500.0
    assert short.window(c)[0] == pytest.approx(2.0 * 190.0 / c) and long.window(c)[0] == pytest.approx(2.0 * 1500.0 / c)
    assert window_end_s(short, c) == pytest.approx(2.0 * 3000.0 / c + 0.25, abs=1e-3)


# --- the simulator ----------------------------------------------------------------------------------------------------

def test_the_records_carry_their_own_pulse_and_window(mixed):
    assert mixed.kinds == ["long", "short"] * 5
    assert np.diff(mixed.times) == pytest.approx([19.0, 4.3] * 4 + [19.0])
    c = mixed.records[0].environment.sound_speed
    for kind, r in zip(mixed.kinds, mixed.records):
        w, s = r.transmit.waveform, r.samples
        assert w.type == core.WaveformType.Hfm and (w.f_start, w.f_stop) == (4000.0, 6000.0)
        assert w.duration == (2.0 if kind == "long" else 0.25)
        assert s.start_time == pytest.approx(2.0 * (1500.0 if kind == "long" else 190.0) / c)
        assert len(w.replica) == 0                                                       # analytic HFM: closed-form, no sampled replica
    assert len({r.transmit.waveform.source_level_db for r in mixed.records}) == 1


def test_the_long_pings_are_the_baseline_pings_at_the_same_times(mixed, alone):
    """The short pings draw their noise from a generator of their own: with the mode on, every long ping is, to 4e-8 of
    its peak, the ping the baseline alone sends at that time. In this simulation the mode costs the long mode nothing on a
    ping (it does not model one ping's echoes arriving in the next one's window: docs/design/short_range_mode.md); the cost
    is the update rate."""
    longs = [r for k, r in zip(mixed.kinds, mixed.records) if k == "long"]
    assert len(longs) == len(alone.records) == 5
    for a, b in zip(longs, alone.records):
        assert a.transmit.time_ns == b.transmit.time_ns
        # Equal but for the last bits of the transmit time (a sum of the two intervals against a product): 4e-8 of the peak.
        assert np.max(np.abs(a.samples.array - b.samples.array)) <= 1e-6 * np.max(np.abs(b.samples.array))


def test_the_simulator_refuses_a_schedule_whose_windows_overlap():
    with pytest.raises(ValueError, match="long ping's window closes"):
        run_scenario(scene_config(count=2, interval=18.0))
    sc = scene_config(count=2)
    sc["sonar_overrides"]["short_range"]["interval_s"] = 4.0
    with pytest.raises(ValueError, match="short ping's window closes"):
        run_scenario(sc)
    sc = scene_config(count=2)
    sc["platform"]["raster"] = {"x": [0.0, 2.0, 1.0], "y": [0.0, 1.0, 1.0]}
    with pytest.raises(ValueError, match="straight run only"):
        run_scenario(sc)


# --- the chain on a mixed stream (both engines) ----------------------------------------------------------------------

@pytest.mark.parametrize("engine", ["python", "cpp"])
def test_the_detector_is_planned_for_each_pings_own_pulse(engine):
    """Two pings of one window and two pulses: the detector's plan (its thresholds follow from the pulse's autocorrelation)
    after a long ping then a short one is the plan a chain makes for the short ping alone. Before, both engines kept the
    long ping's plan when the two maps had the same number of cells (thresholds 0.002 dB apart for these two pulses)."""
    over = {"receive": {"kind": "baseband", "sample_rate": 8000.0, "window": {"range": [1500.0, 1800.0]}},
            "short_range": {"waveform": {"duration": 0.25}, "window": {"range": [1500.0, 1800.0]}, "interval_s": 3.0}}
    long = SonarModel.load("popoto_long_range", over)
    rng = np.random.default_rng(1)
    scene = Scene().add_points([[0.0, 1650.0, 30.0]], target_strength_db=10.0)

    def ping(model, i):
        return simulate_ping(model, make_pose(position=(0.0, 0.0, 30.0)), scene, environment={"sound_speed": 1500.0}, sequence=i,
                             time_ns=int(5e9 * i), noise_rms=1e-4, rng=rng)

    def plan_and_cells(records):
        with LiveChain({"engine": engine}) as chain:
            for r in records:
                chain.process(r.copy())
            return chain.detector, len(chain.last["ranges"])

    first = ping(long, 0)
    _, cells = plan_and_cells([first])
    short = None
    for r1 in np.arange(1797.0, 1803.0, 0.25):             # the short window whose map has the long one's number of cells
        over["short_range"]["window"]["range"][1] = float(r1)
        cand = ping(SonarModel.from_config(short_range_config(SonarModel.load("popoto_long_range", over).config)), 1)
        if plan_and_cells([cand])[1] == cells:
            short = cand
            break
    assert short is not None
    mixed_plan, _ = plan_and_cells([first, short])
    alone_plan, _ = plan_and_cells([short])
    long_plan, _ = plan_and_cells([first])
    assert long_plan != alone_plan                          # the two pulses have different plans
    assert mixed_plan == alone_plan


def test_both_engines_give_the_same_report_on_the_mixed_stream(reports):
    want, got = reports["python"], reports["cpp"]
    assert len(want) == len(got) == 10
    for w, g in zip(want, got):
        assert len(w["detections"]) == len(g["detections"])
        for a, b in zip(w["detections"], g["detections"]):
            assert a["range_m"] == pytest.approx(b["range_m"], abs=0.05) and a["bearing_deg"] == pytest.approx(b["bearing_deg"], abs=0.05)
            assert a["snr_db"] == pytest.approx(b["snr_db"], abs=0.05)
        assert [(t["id"], t["kind"]) for t in w["tracks"]] == [(t["id"], t["kind"]) for t in g["tracks"]]
        for a, b in zip(w["tracks"], g["tracks"]):
            for key in ("x", "y", "vx", "vy", "range_m"):
                assert a[key] == pytest.approx(b[key], abs=0.05), key


@pytest.mark.parametrize("engine", ["python", "cpp"])
def test_with_the_mode_the_near_and_far_targets_are_detected_and_tracked(mixed, reports, engine):
    reps = reports[engine]
    for kind, rep in zip(mixed.kinds, reps):
        dets = rep["detections"]
        if kind == "short":                                  # the near object on every short ping, never on a long one
            assert at_range(dets, 800.0, 80.0) and all(d["range_m"] < 3000.0 for d in dets)
        else:
            assert at_range(dets, 12000.0, 30.0) and all(d["range_m"] >= 1500.0 for d in dets)
    last = reps[-1]["tracks"]
    assert any(abs(t["range_m"] - 12000.0) < 30.0 for t in last)                            # the ship, 12 km
    assert any(near(NEAR, t, 40.0) for t in last)            # the near object (track positions are in the first ping's frame)


def test_without_the_mode_the_near_target_is_not_seen(alone, alone_reports):
    """The blind range is real: the baseline's window opens at c T / 2 = 1.5 km (it cannot listen while it sends its 2 s
    pulse), so the object at 800 m is in no record and no detection or track is near it, in either engine."""
    c = alone.records[0].environment.sound_speed
    assert all(r.samples.start_time == pytest.approx(2.0 * 1500.0 / c) for r in alone.records)
    for engine in ("python", "cpp"):
        reps = alone_reports[engine]
        assert all(d["range_m"] >= 1500.0 for rep in reps for d in rep["detections"])
        assert not any(abs(t["range_m"] - 800.0) < 300.0 for rep in reps for t in rep["tracks"])


@pytest.mark.parametrize("engine", ["python", "cpp"])
def test_a_mover_crossing_the_hand_over_range_is_one_track(mixed, reports, engine):
    """The mover opens from 1300 m at 4 m/s: the short pings see it from the first, the long ones once it is beyond 1.5 km.
    Its detections from both kinds of ping go to one track, which keeps its id from its confirmation to the last ping."""
    reps = reports[engine]
    kinds_seen, ids = set(), []
    for kind, t_, rep in zip(mixed.kinds, mixed.times, reps):
        truth = np.hypot(CROSSING[0] - 1.5 * t_, CROSSING[1] + 4.0 * t_)
        if at_range(rep["detections"], truth, 40.0):
            kinds_seen.add(kind)
        here = [t for t in rep["tracks"] if abs(t["range_m"] - truth) < 60.0]
        assert len(here) <= 1
        if here:
            ids.append(here[0]["id"])
    assert kinds_seen == {"long", "short"}
    assert len(ids) >= 5 and len(set(ids)) == 1
    assert np.hypot(CROSSING[0] - 1.5 * mixed.times[-1], CROSSING[1] + 4.0 * mixed.times[-1]) > 1700.0     # it did cross


@pytest.mark.parametrize("engine", ["python", "cpp"])
def test_the_long_targets_detections_are_the_baselines(mixed, alone_reports, reports, engine):
    """The cost to the 12 km ship on a ping: none in this simulation (its long pings are the baseline's, above, and the chain
    plans each ping for its own pulse): its detections are the baseline's (within 1e-4 dB and 1e-4 degrees: the records
    differ by 4e-8 of their peak, above)."""
    base = alone_reports[engine]
    longs = [rep for k, rep in zip(mixed.kinds, reports[engine]) if k == "long"]
    for a, b in zip(longs, base):
        da, db = at_range(a["detections"], 12000.0, 30.0), at_range(b["detections"], 12000.0, 30.0)
        assert len(da) == len(db) == 1
        assert da[0]["range_m"] == pytest.approx(db[0]["range_m"], abs=0.01)
        assert da[0]["bearing_deg"] == pytest.approx(db[0]["bearing_deg"], abs=1e-4) and da[0]["snr_db"] == pytest.approx(db[0]["snr_db"], abs=1e-4)


# --- the stacked rows on the short pings ------------------------------------------------------------------------------

def test_the_rows_elevation_on_the_short_pings_at_1km():
    """popoto_elevation_free's three targets near 1 km (inside the 2 s pulse's blind range) with the shipped long pulse and the
    short-range mode: the short pings give each its depth as popoto_elevation_free does with the former 1 s linear sweep (within
    2 m; tests/python/test_elevation.py), in both engines."""
    from test_elevation import CHAIN, QUIET
    res = run_scenario("popoto_elevation_short_range")
    assert res.kinds == ["long", "short"] * 3
    chain = dict(CHAIN, elevation=dict(QUIET, roll_sigma_deg=0.2))
    targets = {(-300.0, 900.0): 10.0, (100.0, 1000.0): 60.0, (500.0, 1100.0): 160.0}
    for engine in ("python", "cpp"):
        reps = chain_run(res.records, engine, chain)
        assert all(not rep["detections"] for k, rep in zip(res.kinds, reps) if k == "long")      # blind inside 1.5 km
        last = reps[-1]
        assert last["rows"] == 3 and len(last["tracks"]) == 3, engine
        for t in last["tracks"]:
            (x, y), depth = min(targets.items(), key=lambda kv: np.hypot(kv[0][0] - t["x"], kv[0][1] - t["y"]))
            assert t["depth_m"] == pytest.approx(depth, abs=2.0), engine


@pytest.mark.parametrize("engine", ["python", "cpp"])
def test_mixed_stream_classifies_far_mover_near_static_and_crossing_mover(mixed, reports, engine):
    """Observable-window seen (D-269): neither the 12 km ship nor the 800 m static object is penalised for pings whose
    receive window did not cover its range, so all three scene targets get their true classifications."""
    last = reports[engine][-1]["tracks"]
    t_end = mixed.times[-1]
    ship_tracks = [t for t in last if abs(t["range_m"] - 12000.0) < 40.0]
    near_tracks = [t for t in last if near(NEAR, t, 40.0)]
    cross_r = np.hypot(CROSSING[0] - 1.5 * t_end, CROSSING[1] + 4.0 * t_end)
    cross_tracks = [t for t in last if abs(t["range_m"] - cross_r) < 60.0]
    assert len(ship_tracks) == 1 and ship_tracks[0]["kind"] == "mover" and ship_tracks[0]["seen"] >= 0.99
    assert len(near_tracks) == 1 and near_tracks[0]["kind"] == "static" and near_tracks[0]["seen"] >= 0.99
    assert len(cross_tracks) == 1 and cross_tracks[0]["kind"] == "mover"


@pytest.fixture(scope="module")
def sparse_mixed():
    sc = scene_config(count=16, interval=6.5)
    sc["sonar_overrides"]["receive"]["window"] = {"range": [1500.0, 3200.0]}
    sc["sonar_overrides"]["short_range"]["every"] = 3
    sc["scene"] = [s for s in sc["scene"] if s["label"] == "near"]
    return run_scenario(sc)


@pytest.mark.parametrize("engine", ["python", "cpp"])
def test_sparse_short_pings_keep_and_classify_the_near_track(sparse_mixed, engine):
    """With every=3 (one short ping per three long pings: 93% of the baseline's long-range update rate), the 800 m object
    lies inside the long pings' blind range on all three intervening long pings; with ObservableWindow it is not dropped
    at max_misses=3 and is classified static after 4 short pings."""
    assert sparse_mixed.kinds.count("short") == 4
    reps = chain_run(sparse_mixed.records, engine)
    near_tracks = [t for t in reps[-1]["tracks"] if near(NEAR, t, 40.0)]
    assert len(near_tracks) == 1 and near_tracks[0]["kind"] == "static" and near_tracks[0]["seen"] >= 0.99


@pytest.fixture(scope="module")
def fast_overlap():
    sc = scene_config(count=8, interval=6.5)
    sc["sonar_overrides"]["receive"]["window"] = {"range": [1500.0, 3200.0]}
    sc["platform"]["velocity"] = [0.0, 0.0, 0.0]
    sc["scene"] = [{"type": "points", "label": "fast", "positions": [[0.0, 2000.0, 30.0]],
                    "target_strength_db": 15.0, "velocity": [0.0, 8.0, 0.0]}]
    return run_scenario(sc)


@pytest.mark.parametrize("engine", ["python", "cpp"])
def test_fast_mover_in_overlap_zone_stays_one_mover_track(fast_overlap, engine):
    """An 8 m/s radial mover at 2.0 km is seen by both 2.0 s and 0.25 s sweeps, jumping ~42 m between pulses (14x range_sigma);
    the pulse-transition radial variance inflation keeps it one confirmed mover track."""
    reps = chain_run(fast_overlap.records, engine)
    ids = [t["id"] for rep in reps for t in rep["tracks"]]
    assert len(set(ids)) == 1
    last = reps[-1]["tracks"]
    assert len(last) == 1 and last[0]["kind"] == "mover" and last[0]["speed_m_s"] == pytest.approx(8.0, abs=1.2)


def test_short_range_source_energy_db_emulator_guard_and_coverage_refresh(mixed):
    from gpusonar import buildspec as bs
    from gpusonar import coverage
    from gpusonar.sources.flank_stream import FlankBoardEmulator
    base = SonarModel.load("popoto_long_range").config
    wf = dict(base["transmit"]["waveform"])
    wf.pop("source_level_db_rms", None)
    wf["source_energy_db"] = 200.0
    cfg = dict(base, transmit={"waveform": wf}, short_range=copy.deepcopy(SR))
    long_m = SonarModel.from_config(cfg)
    short_m = SonarModel.from_config(short_range_config(cfg))
    short_from_loaded = SonarModel.from_config(short_range_config(long_m.config))
    assert short_m.source_level_db_rms == pytest.approx(long_m.source_level_db_rms, abs=1e-6)
    assert short_from_loaded.source_level_db_rms == pytest.approx(long_m.source_level_db_rms, abs=1e-6)

    with pytest.raises(ValueError, match="short_range"):
        FlankBoardEmulator(mixed.records[:2], ping_interval=25.0)

    spec = bs.load("popoto_face_1x32")
    derived = bs.derive(spec)
    cov_opts = {"classes": coverage.classes_of(bs.target_classes_of(spec, range_m=12000.0)),
                "budget": coverage.budget_of(derived, 5.0),
                "water_depth_m": 200.0,
                "bottom": {"speed": 1650.0, "density": 1.9, "attenuation": 0.8}}
    cov = core.Coverage(coverage.cpp_options(cov_opts))
    cov.set_pd_table(*coverage.pd_table(mixed.records[0], {}))
    iso = coverage.water([0.0, 200.0], [1500.0, 1500.0])
    ages, ends = [], []
    for r in mixed.records[:4]:
        c = json.loads("{" + cov.update(r, (0.0, 0.0, 30.0), 200.0, iso) + "}")["coverage"]
        ages.append(c["age_pings"])
        ends.append(c["ranges_m"][-1])
    assert ages == [0, 0, 0, 0]
    assert ends[0] > 10000 and ends[1] <= 3000 and ends[2] > 10000 and ends[3] <= 3000


def test_cross_ping_echo_passband_matches_baseband_and_matched_filter_rejects():
    """A target at 4800 m illuminated by a short ping (window [190, 3000] m, interval_s = 4.3 s) returns at 2*4800/1500 =
    6.40 s, arriving 2.10 s into the next long ping (apparent range 1575.0 m = 4800 - 3225.0 m). Verify:
    (1) cross_ping off leaves the long ping silent; (2) cross_ping on places the echo at 1575.0 m with ComplexBaseband
    matching RealPassband -> to_baseband in amplitude and phase."""
    sr_block = {
        "waveform": {"duration": 0.25},
        "window": {"range": [190.0, 3000.0]},
        "every": 1,
        "interval_s": 4.3,
    }

    def make_sc(kind: str, sample_rate: float, cross: bool):
        return {
            "name": "cross_echo_check",
            "sonar": "flank_32",
            "sonar_overrides": {
                "transmit": {"waveform": {"type": "lfm", "f_start": 4000.0, "f_stop": 6000.0, "duration": 1.0,
                                          "source_level_db_rms": 197.0, "window_alpha": 0.1}},
                "receive": {"kind": kind, "sample_rate": sample_rate, "window": {"range": [1450.0, 2400.0]}},
                "short_range": dict(copy.deepcopy(sr_block), cross_ping=cross),
            },
            "fidelity": "free_field",
            "environment": {"sound_speed": 1500.0, "absorption": "none"},
            "platform": {"position": [0.0, 0.0, 30.0], "velocity": [1.5, 0.0, 0.0]},
            "pings": {"count": 3, "interval": 5.0},
            # Ping 0 (long, [1450, 2400]), Ping 1 (short at t=5.0 s, [190, 3000]), Ping 2 (long at t=9.3 s, [1450, 2400]).
            # Target at y = 4800 m: echo from Ping 1 arrives ~6.40 s after Ping 1 -> ~2.10 s after Ping 2 (~1575.0 m).
            "scene": [{"type": "points", "label": "beyond_short", "positions": [[0.0, 4800.0, 30.0]], "target_strength_db": 25.0}],
            "receiver": {"adc": False, "noise_rms": 0.0},
            "seed": 19,
        }

    off_bb = run_scenario(make_sc("baseband", 8000.0, False)).records
    on_bb = run_scenario(make_sc("baseband", 8000.0, True)).records
    on_pb = run_scenario(make_sc("real", 24000.0, True)).records

    assert np.max(np.abs(off_bb[2].samples.array)) == 0.0
    arr_bb = on_bb[2].samples.array
    assert np.max(np.abs(arr_bb)) > 0.0
    extra = json.loads(on_bb[2].metadata.extra_json)["gpusonar"]["cross_ping"]
    assert extra["applied_pings"] == 2

    pb_rec = on_pb[2].copy()
    core.to_baseband(pb_rec)
    arr_pb = pb_rec.samples.array
    ch = int(np.unravel_index(int(np.argmax(np.abs(arr_bb))), arr_bb.shape)[0])
    t_bb = on_bb[2].samples.start_time + np.arange(arr_bb.shape[1]) / on_bb[2].samples.sample_rate
    t_pb = pb_rec.samples.start_time + np.arange(arr_pb.shape[1]) / pb_rec.samples.sample_rate
    peak_k = int(np.argmax(np.abs(arr_bb[ch])))
    t_peak = float(t_bb[peak_k])
    assert 0.5 * 1500.0 * t_peak == pytest.approx(4800.0 - 0.5 * 1500.0 * 4.3, abs=35.0)
    pb_at_peak = (np.interp(t_peak, t_pb, arr_pb[ch].real) + 1j * np.interp(t_peak, t_pb, arr_pb[ch].imag)) * np.exp(
        2j * np.pi * (pb_rec.samples.center_frequency - on_bb[2].samples.center_frequency) * t_peak
    )
    phase_diff_deg = abs(float(np.degrees(np.angle(pb_at_peak * np.conj(arr_bb[ch, peak_k])))))
    assert phase_diff_deg < 3.0
    assert np.abs(pb_at_peak - arr_bb[ch, peak_k]) / np.abs(arr_bb[ch, peak_k]) < 0.12


@pytest.fixture(scope="module")
def shelf_cross_ping():
    """Shallow 100 m sand shelf with seabed reverberation (`lambert`, -27 dB) and `image_source` multipath:
    compare `cross_ping: False` vs `cross_ping: True` on an 8-ping (4 long + 4 short) `short_range` run."""
    def build(cross: bool):
        sc = load_scenario_config("popoto_short_range_mode", expand=False)
        sc["fidelity"] = "image_source"
        sc["environment"] = {"base": "coastal_12c_sand", "water_depth_m": 100.0, "wind_speed_m_s": 5.0,
                             "shipping": 0.5, "absorption": "ainslie_mccolm"}
        sc["propagation"] = {"surface_z": 0.0, "max_order": 4}
        sc["reverberation"] = [{"model": "lambert", "boundary_z": 100.0, "mu_db": -27.0}]
        sc["pings"] = {"count": 8, "interval": 8.0, "cross_ping": cross}
        sc.setdefault("sonar_overrides", {})["transmit"] = {
            "waveform": {"type": "lfm", "f_start": 4000.0, "f_stop": 6000.0, "duration": 1.0,
                         "source_level_db_rms": 197.0, "window_alpha": 0.1}
        }
        sc["sonar_overrides"]["receive"] = {"kind": "baseband", "sample_rate": 8000.0, "window": {"range": [1500.0, 3600.0]}}
        sc["sonar_overrides"]["short_range"] = {
            "waveform": {"duration": 0.25},
            "window": {"range": [190.0, 3000.0]},
            "every": 1,
            "interval_s": 4.3,
        }
        sc["scene"] = [
            {"type": "points", "label": "near_object", "positions": [[200.0, 800.0, 45.0]], "target_strength_db": 22.0},
            {"type": "points", "label": "mid_mover", "positions": [[0.0, 2200.0, 50.0]],
             "target_strength_db": 25.0, "velocity": [4.0, 0.0, 0.0]},
        ]
        return run_scenario(sc)

    off_res, on_res = build(False), build(True)
    return {
        "off": off_res,
        "on": on_res,
        "reps_on_py": chain_run(on_res.records, "python"),
        "reps_on_cpp": chain_run(on_res.records, "cpp"),
        "reps_off_py": chain_run(off_res.records, "python"),
    }


@pytest.mark.parametrize("engine", ["python", "cpp"])
def test_cross_ping_reverberation_on_shallow_shelf_through_both_engines(shelf_cross_ping, engine):
    off_res, on_res = shelf_cross_ping["off"], shelf_cross_ping["on"]
    # Ping 2 is the first long ping preceded by a short ping (Ping 1): their difference is purely cross-ping arrivals.
    diff = on_res.records[2].samples.array - off_res.records[2].samples.array
    assert np.mean(np.abs(diff) ** 2) > 0.0
    p_off = float(np.mean(np.abs(off_res.records[2].samples.array) ** 2))
    p_on = float(np.mean(np.abs(on_res.records[2].samples.array) ** 2))
    rise_db = 10.0 * np.log10(p_on / p_off)
    # Because r_short(R) = R + 3.19 km is farther out and 6 dB (0.25 s vs 1.0 s here; 9 dB vs 2.0 s) weaker,
    # cross-ping seabed reverberation raises the long ping's total power by well under 0.5 dB.
    assert -0.05 < rise_db < 0.5

    reps_on = shelf_cross_ping["reps_on_py" if engine == "python" else "reps_on_cpp"]
    last_on = reps_on[-1]["tracks"]
    last_py = shelf_cross_ping["reps_on_py"][-1]["tracks"]
    last_off = shelf_cross_ping["reps_off_py"][-1]["tracks"]
    by_id = {t["id"]: t for t in last_on}
    near = [by_id.get(t["parent"], t) for t in last_on if np.hypot(t["x"] - 200.0, t["y"] - 800.0) < 180.0]
    far = [by_id.get(t["parent"], t) for t in last_on if abs(t["y"] - 2200.0) < 250.0]
    assert near and any(t["kind"] in ("static", "line") for t in near)
    assert far and any(t["kind"] == "mover" for t in far)
    assert [(t["id"], t["kind"]) for t in last_on] == [(t["id"], t["kind"]) for t in last_py]
    assert [(t["id"], t["kind"]) for t in last_on] == [(t["id"], t["kind"]) for t in last_off]


def test_short_range_study_carryover_quantifies_inter_ping_reverberation():
    import importlib.util
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("short_range_study", root / "tools" / "short_range_study.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    co = mod.carryover(bellhop=False)
    assert co["range_shift_short_to_long_m"] == pytest.approx(3187.5)
    assert co["range_shift_long_to_short_m"] == pytest.approx(14200.0)
    shelf = co["sites"]["shelf_100m_sand"]
    assert 0.0 < shelf["short_into_next_long_max_rise_db"] < 0.25
    assert 0.0 < shelf["long_into_next_short_max_rise_db"] < 0.10


# --- mixed-window UDP & HSB streaming for short_range mode (sonar-ybfw / Q13) ------------------------------------------

@pytest.fixture(scope="module")
def real_mixed_stream():
    """Four interleaved real-passband pings (long 2.0 s, short 0.25 s, long 2.0 s, short 0.25 s) on flank_32 at 24 kHz:
    a near static target at 500 m (inside the 2.0 s pulse's 1.5 km blind zone) and a far mover at 1850 m."""
    sc = {
        "name": "short_range_stream_real",
        "sonar": "flank_32",
        "fidelity": "free_field",
        "sonar_overrides": {
            "transmit": {"waveform": {"type": "hfm", "f_start": 4000.0, "f_stop": 6000.0, "duration": 2.0,
                                      "source_level_db_rms": 197.0, "window_alpha": 0.1}},
            "receive": {"kind": "real", "sample_rate": 24000.0, "window": {"range": [1500.0, 2200.0]}},
            "short_range": {
                "waveform": {"duration": 0.25},
                "window": {"range": [190.0, 900.0]},
                "every": 1,
                "interval_s": 2.0,
            },
        },
        "environment": {"sound_speed": 1500.0, "absorption": "none"},
        "platform": {"position": [0.0, 0.0, 0.0], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
        "pings": {"count": 4, "interval": 5.5},
        "scene": [
            {"type": "points", "label": "near", "positions": [[-60.0, 500.0, 0.0]], "target_strength_db": 14.0},
            {"type": "points", "label": "far", "positions": [[40.0, 1850.0, 0.0]], "target_strength_db": 18.0,
             "velocity": [-5.0, 0.0, 0.0]},
        ],
        "receiver": {"adc": True, "noise_rms": 1e-5},
        "seed": 41,
    }
    res = run_scenario(sc)
    sonar = SonarModel.load(sc["sonar"], sc["sonar_overrides"])
    short_sonar = SonarModel.from_config(short_range_config(sonar.config))
    return sc, sonar, short_sonar, res


def _assert_mixed_records_match(got, want, kinds, check_samples=True):
    assert len(got) == len(want) == len(kinds)
    lsb = want[0].metadata.adc_full_scale / 2**23
    for kind, g, w in zip(kinds, got, want):
        assert g.transmit.time_ns == w.transmit.time_ns
        assert g.metadata.sequence == w.metadata.sequence
        assert g.transmit.waveform.type == w.transmit.waveform.type == core.WaveformType.Hfm
        assert g.transmit.waveform.duration == pytest.approx(2.0 if kind == "long" else 0.25)
        assert g.samples.start_time == pytest.approx(w.samples.start_time, abs=1.0 / w.samples.sample_rate)
        if check_samples:
            assert g.samples.sample_rate == w.samples.sample_rate
            assert g.samples.n_samples == w.samples.n_samples
            assert float(np.abs(g.samples.array - w.samples.array).max()) <= 0.55 * lsb


def test_mixed_short_range_blocks_and_hsb_frames_assemble_in_python_and_cpp(real_mixed_stream):
    """sonar-ybfw (Q13): FlankBoardEmulator, BoardStreamEmulator + BoardMerger/BoardMergerCpp, and hsb.FrameStream +
    hsb.FrameReceiver stream interleaved 2.0 s long and 0.25 s short_range pings using GSFB template_id (1=long,
    2=short), assembling each PingRecord with its true start_time, sample_rate, n_samples and Waveform in Python & C++
    (both raw passband and streaming baseband decimation)."""
    from gpusonar.sources import PingAssembler
    from gpusonar.sources import board_merge as bm
    from gpusonar.sources import flank_stream as fs
    from gpusonar.sources import hsb

    sc, sonar, short_sonar, res = real_mixed_stream
    records = res.records
    assert res.kinds == ["long", "short", "long", "short"]
    c = float(records[0].environment.sound_speed)
    t0_ns = int(records[0].transmit.time_ns)
    start_ns = t0_ns if t0_ns > 0 else 1_700_000_000_000_000_000
    timed = []
    for r in records:
        rc = r.copy()
        if t0_ns == 0:
            t = rc.transmit
            t.time_ns += start_ns
            rc.transmit = t
        timed.append(rc)

    # 1. Whole-array GSFB stream -> Python & C++ PingAssembler (raw and streaming decimate).
    emu = fs.FlankBoardEmulator(timed)
    blocks = list(emu.blocks())
    seen_tids = {fs.decode_header(b)["template_id"] for b in blocks if fs.decode_header(b)["tx_sample"] >= 0}
    assert seen_tids == {1, 2}

    long_tpl = sonar.make_record(core.Pose(), environment={"sound_speed": c})
    short_tpl = short_sonar.make_record(core.Pose(), environment={"sound_speed": c})
    pa_py = PingAssembler(sonar, sound_speed=c)
    pa_cc = core.PingAssemblerCpp(long_tpl, secondary_template=short_tpl)
    got_py = [r for b in blocks for r in pa_py.feed(b)] + pa_py.finish()
    got_cc = [r for b in blocks for r in pa_cc.feed(b)] + list(pa_cc.finish())
    _assert_mixed_records_match(got_py, timed, res.kinds)
    _assert_mixed_records_match(got_cc, timed, res.kinds)

    pa_dec_py = PingAssembler(sonar, sound_speed=c, decimate={"output_rate": 8000.0})
    pa_dec_cc = core.PingAssemblerCpp(long_tpl, decimate={"output_rate": 8000.0}, secondary_template=short_tpl)
    dec_py = [r for b in blocks for r in pa_dec_py.feed(b)] + pa_dec_py.finish()
    dec_cc = [r for b in blocks for r in pa_dec_cc.feed(b)] + list(pa_dec_cc.finish())
    _assert_mixed_records_match(dec_py, timed, res.kinds, check_samples=False)
    _assert_mixed_records_match(dec_cc, timed, res.kinds, check_samples=False)
    for g_py, g_cc in zip(dec_py, dec_cc):
        assert g_py.samples.sample_rate == g_cc.samples.sample_rate == 8000.0
        assert g_py.samples.n_samples == g_cc.samples.n_samples
        np.testing.assert_allclose(g_py.samples.array, g_cc.samples.array, rtol=1e-5, atol=1e-6)

    # 2. Per-board streams -> BoardMerger & BoardMergerCpp preserve template_id byte-for-byte.
    boards = [{"id": 0, "first": 0, "count": 16}, {"id": 1, "first": 16, "count": 16}]
    b_emu = bm.BoardStreamEmulator(timed, None, boards, start_offsets=[0, -513], start_ns=start_ns)
    b_blocks = b_emu.blocks()
    m_py = bm.BoardMerger.from_options({"channels": boards}, sonar)
    m_cc = core.BoardMergerCpp({"channels": boards}, sonar.n_elements, sonar.sample_rate)
    merged_py = [m for _, b in b_blocks for m in m_py.feed(b)] + m_py.finish()
    merged_cc = [m for _, b in b_blocks for m in m_cc.feed(b)] + list(m_cc.finish())
    assert merged_py == merged_cc
    pa_m = PingAssembler(sonar, sound_speed=c)
    got_merged = [r for b in merged_py for r in pa_m.feed(b)] + pa_m.finish()
    _assert_mixed_records_match(got_merged, timed, res.kinds)

    # 3. Sensor Bridge FrameStream & FrameReceiver (whole-array and per-board).
    frame = 400
    hsb_stream = hsb.FrameStream(timed, frame, lead_seconds=0.5)
    hsb_frames = list(hsb_stream)
    assert {len(f) for f in hsb_frames} == {hsb.frame_bytes(32, frame)}
    rx_whole = hsb.FrameReceiver(sonar, sound_speed=c, frame_samples=frame)
    got_hsb = [r for k, f in enumerate(hsb_frames) for r in rx_whole.take(f, {"frame_number": k, "frame_bytes_received": len(f)})] + rx_whole.finish()
    _assert_mixed_records_match(got_hsb, timed, res.kinds)

    hsb_pb = list(hsb.FrameStream(timed, frame, lead_seconds=0.5, boards=boards, start_offsets=[0, -400]))
    rx_pb = hsb.FrameReceiver(sonar, sound_speed=c, frame_samples=frame, boards={"channels": boards})
    got_hsb_pb = [r for k, f in enumerate(hsb_pb) for r in rx_pb.take(f, {"frame_number": k, "frame_bytes_received": len(f)})] + rx_pb.finish()
    _assert_mixed_records_match(got_hsb_pb, timed, res.kinds)


def test_mixed_short_range_udp_emulation_and_program_detect_near_and_far_targets(tmp_path, real_mixed_stream):
    """sonar-ybfw (Q13): end-to-end UDP streaming over FlankUdpSource and build/bin/sonar_live (--export-template writes
    long + short_range templates) detects both the 500 m near object on short pings and the 1850 m mover on long pings,
    matching direct LiveChain execution in both Python and C++."""
    import pathlib
    import shlex
    import socket
    import subprocess
    import sys
    import time

    from gpusonar.sources import FlankBoardEmulator, make_source

    sc, sonar, _, res = real_mixed_stream
    records = res.records
    c = float(records[0].environment.sound_speed)
    chain_cfg = {"bearings_deg": [-30.0, 30.0, 1.0], "min_snr_db": 10.0, "backend": "host",
                 "tracker": {"confirm_hits": 2}}
    direct_py = chain_run(records, "python", chain_cfg)
    direct_cc = chain_run(records, "cpp", chain_cfg)

    # 1. End-to-end Python FlankUdpSource over loopback UDP socket -> both LiveChain engines.
    src = make_source({"type": "flank_udp", "sonar": sc["sonar"], "sonar_overrides": sc["sonar_overrides"],
                       "port": 0, "sound_speed": c, "max_pings": 4, "timeout": 10.0})
    try:
        FlankBoardEmulator(records, start_ns=1_700_000_000_000_000_000).send(src.port, pace=0.05).join(timeout=60.0)
        udp_records = list(src)
    finally:
        src.close()
    if src.assembler.lost_samples or len(udp_records) < 4:
        pytest.skip(f"UDP loopback dropped data: {len(udp_records)} of 4 pings")

    for engine, direct in (("python", direct_py), ("cpp", direct_cc)):
        reps = chain_run(udp_records, engine, chain_cfg)
        assert len(reps) == 4
        for kind, rep, want in zip(res.kinds, reps, direct):
            target_r = 500.0 if kind == "short" else 1850.0
            assert at_range(rep["detections"], target_r, 35.0), (engine, kind, rep["detections"])
            assert len(rep["detections"]) == len(want["detections"])
        tracks = reps[-1]["tracks"]
        assert any(abs(t["range_m"] - 504.0) < 35.0 for t in tracks)
        assert any(abs(t["range_m"] - 1850.0) < 45.0 for t in tracks)

    # 2. --export-template writes 2 templates (long + short_range) and build/bin/sonar_live --udp processes the stream.
    root = pathlib.Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "tools"))
    try:
        import sonar_live
    finally:
        sys.path.pop(0)

    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()

    tpl_path = tmp_path / "mixed_template.h5"
    rep_path = tmp_path / "mixed_report.jsonl"
    deploy = {
        "source": {"sonar": sc["sonar"], "sonar_overrides": sc["sonar_overrides"], "port": port,
                   "host": "127.0.0.1", "sound_speed": c, "timeout": 10.0},
        "chain": chain_cfg,
        "output": {"report": str(rep_path)},
    }
    exe = root / "build" / "bin" / "sonar_live"
    cmd = shlex.split(sonar_live.export_template(deploy, str(tpl_path), str(exe)))
    reader = core.RecordReader(str(tpl_path))
    assert len(reader) == 2
    assert reader.read(0).transmit.waveform.duration == pytest.approx(2.0)
    assert reader.read(1).transmit.waveform.duration == pytest.approx(0.25)

    if exe.exists():
        proc = subprocess.Popen([*cmd, "--pings", "4"], stderr=subprocess.PIPE, text=True)
        try:
            time.sleep(0.8)
            FlankBoardEmulator(records, start_ns=1_700_000_000_000_000_000).send(port, pace=0.05).join(timeout=60.0)
            _, err = proc.communicate(timeout=120.0)
        finally:
            proc.kill()
        assert proc.returncode == 0, err[-600:]
        cli_reps = [json.loads(ln) for ln in rep_path.read_text().splitlines() if ln.strip()]
        if "0 dropped, 0 samples lost" in err and len(cli_reps) == 4:
            assert at_range(cli_reps[0]["detections"], 1850.0, 35.0)
            assert at_range(cli_reps[1]["detections"], 504.0, 35.0)
            assert any(abs(t["range_m"] - 504.0) < 35.0 for t in cli_reps[-1]["tracks"])
            assert any(abs(t["range_m"] - 1850.0) < 45.0 for t in cli_reps[-1]["tracks"])


