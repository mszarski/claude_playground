"""Echo time to horizontal range through the record's sound-speed profile (sonar-iiql; libs/live range_map.hpp,
`chain.range_mapping`, docs/tasks/PROFILE_RANGE.md).

The owner, 2026-12-08: "go ahead, use the record and have a default that is flat", then "flat only when no profile is
present, otherwise use it". Held here:

- the table against an independent tracer (the simulator's own rays, sim/own_rays.py) at 12 km in 100 m of summer
  water, where the record's one speed puts the ship ~200 m too far;
- a record without a profile, or with one of one speed, and `mode: flat`, give the chain of before bit for bit;
- the two engines map alike (both use core.LiveRangeMapper / libs/live RangeMapper);
- a shadow is said, not guessed; the validator says what is wrong with a record's profile;
- the simulator writes a scenario's profile into the record, and `profile_known: false` writes none.
"""
import copy
import hashlib
import json
import pathlib

import numpy as np
import pytest

import gpusonar as gs
from gpusonar.live import LiveChain

core = gs.core
ROOT = pathlib.Path(__file__).resolve().parents[2]
SCENES = ROOT / "tests" / "python" / "data" / "scenes"

# flank_12km_summer_profile's water (sonar-h8wx; configs/environments/shelf_100m_sand_summer_profile.yaml, ILLUSTRATIVE)
SUMMER = {"depth": [0.0, 15.0, 30.0, 100.0], "speed": [1522.0, 1520.0, 1492.0, 1490.0]}
# flank_12km_winter_profile's (configs/environments/shelf_100m_sand_winter_profile.yaml, ILLUSTRATIVE): the "climatology"
# of the wrong-profile case
WINTER = {"depth": [0.0, 100.0], "speed": [1480.0, 1481.7]}
C_REC = 1522.0                     # the record's speed: the summer profile at the surface (environment.py reference depth 0)


def _record(profile=None, c=C_REC, z=10.0, window=(11300.0, 12700.0), water=float("nan")):   # noqa: B008
    """A record that carries only what the mapper reads: the window, the speed, the pose's depth, the profile."""
    r = core.PingRecord()
    s = r.samples
    s.kind = core.SampleKind.ComplexBaseband
    fs = 8000.0
    t0 = 2.0 * window[0] / c
    n = int((2.0 * window[1] / c - t0) * fs)
    s.array = np.zeros((1, n), dtype=np.complex64)
    s.sample_rate, s.start_time, s.center_frequency = fs, t0, 5000.0
    r.samples = s
    e = r.environment
    e.sound_speed = c
    e.water_depth = water
    if profile is not None:
        e.profile_depth = list(profile["depth"])
        e.profile_speed = list(profile["speed"])
    r.environment = e
    g = r.geometry
    p = g.rx_pose
    p.position = (0.0, 0.0, z)
    g.rx_pose = p
    g.tx_pose = p
    r.geometry = g
    return r


@pytest.fixture(scope="module")
def own_12km():
    """The simulator's tracer (sim/own_rays.py, NumPy: independent of libs/live raytrace.cpp) from 10 m to 10 m and 4 m at
    12 km in the summer water over the shelf's sand: the first and the strongest arrival."""
    from gpusonar.sim import own_rays
    from gpusonar.sim.bellhop import OceanEnvironment
    env = OceanEnvironment(depth=100.0, ssp_depth=np.array(SUMMER["depth"]), ssp_speed=np.array(SUMMER["speed"]),
                           bottom_speed=1650.0, bottom_density=1.9, bottom_attenuation=0.8)
    a = own_rays.arrivals(env, 5000.0, 10.0, [10.0, 4.0], [12000.0])
    out = {}
    for i, z in enumerate((10.0, 4.0)):
        d, amp = np.asarray(a.delay[i][0]), np.abs(np.asarray(a.amplitude[i][0]))
        out[z] = {"first": float(d.min()), "strongest": float(d[np.argmax(amp)])}
    return out


def test_summer_12km_the_one_speed_is_200_m_long_and_the_table_takes_it_out(own_12km):
    """flank_12km_summer_profile's water: the first arrival from the array (10 m) at 12 km comes after 8.02 s one way
    (own_rays), which the record's 1522 m/s puts at ~12.2 km. Through the record's profile the mapper puts it back at
    12 km to within 3 m (two tracers, ours both; the gate is the agreement measured, 0.3-1 m, with margin), for the
    nominal depth at the array's and at 4 m (a ship)."""
    for z, kw in ((10.0, {}), (4.0, {"target_depth": 4.0})):
        t1 = own_12km[z]["first"]
        r_flat = C_REC * t1
        assert 180.0 < r_flat - 12000.0 < 230.0                       # the bias the L4 study saw
        m = core.LiveRangeMapper(water_depth=100.0, arrival="first", **kw)   # the first arrival's time is what is given
        assert m.prepare(_record(SUMMER), 10.0, float("nan"))
        rng, corr, sigma, status = m.map(r_flat)
        assert status == "profile"
        assert abs(rng - 12000.0) < 3.0, (z, rng)
        assert corr == pytest.approx(rng - r_flat)
        assert 0.0 <= sigma < 8.0        # the spread over the whole column (0.5 to 99.5 m) at 12 km: 5.5 m measured


def test_timing_the_strongest_family_instead_of_the_first(own_12km):
    """The table assumes the detector times the first arrival (the leading edge, D-158). If it times the strongest family
    instead, the mapped range is late by (t_strong - t_first) x the effective speed: measured here, reported, not gated
    (docs/tasks/PROFILE_RANGE.md). It never makes the mapping worse than flat at 12 km in this water."""
    m = core.LiveRangeMapper(water_depth=100.0, target_depth=4.0)
    m.prepare(_record(SUMMER), 10.0)
    first, strong = own_12km[4.0]["first"], own_12km[4.0]["strongest"]
    r_first = m.map(C_REC * first)[0]
    r_strong = m.map(C_REC * strong)[0]
    late = r_strong - r_first
    print(f"strongest family {1e3 * (strong - first):.3f} ms after the first: mapped {late:.2f} m further")
    assert late >= 0.0
    assert late == pytest.approx((strong - first) * 12000.0 / first, abs=2.0)
    assert abs(r_strong - 12000.0) < abs(C_REC * strong - 12000.0)


def test_the_profile_s_own_error_widens_the_sigma(own_12km):
    """`profile_sigma_m_s`: the profile's one-sigma error (a climatology's spread) adds r x sigma / c to the range sigma, in
    quadrature with the depth spread; the range itself does not move. A wrong profile can be worse than none
    (test_wrong_profile_sensitivity): this is how a chain says it does not trust its profile."""
    r_flat = C_REC * own_12km[10.0]["first"]
    plain = core.LiveRangeMapper(water_depth=100.0)
    plain.prepare(_record(SUMMER), 10.0)
    wide = core.LiveRangeMapper(water_depth=100.0, profile_sigma=10.0)
    wide.prepare(_record(SUMMER), 10.0)
    a, b = plain.map(r_flat), wide.map(r_flat)
    assert a[0] == b[0] and a[3] == b[3] == "profile"
    assert b[2] == pytest.approx(np.hypot(a[2], b[0] * 10.0 / C_REC))


@pytest.fixture(scope="module")
def iceland_12km():
    """flank_12km_woa_giuk_iceland_faroe_summer at 12 km (WOA23 site scene, 450 m): own rays from 10 m to the ship's centre
    point at 4 m. Its first arrival is a weak family (about 10 dB under the strongest, 130 m of range earlier); the A10G run
    of 2026-12-09 timed the strongest (the on-bearing detection 247.5 m flat against the strongest family's 257.9 m)."""
    from gpusonar import environment as E
    from gpusonar.config import load_scenario_config
    from gpusonar.sim import own_rays
    from gpusonar.sim.bellhop import OceanEnvironment
    env = E.resolve(load_scenario_config("flank_12km_woa_giuk_iceland_faroe_summer")["environment"], depth=10.0)
    p, b = env["profile"], env["bottom"]
    oe = OceanEnvironment(depth=env["site_water_depth"], ssp_depth=np.array(p["depth"]), ssp_speed=np.array(p["speed"]),
                          bottom_speed=b["speed"], bottom_density=b["density"], bottom_attenuation=b["attenuation"])
    h = float(np.hypot(800.0, 12000.0))
    a = own_rays.arrivals(oe, 5000.0, 10.0, [4.0], [h])
    d, amp = np.asarray(a.delay[0][0]), np.abs(np.asarray(a.amplitude[0][0]))
    return {"profile": p, "bed": env["site_water_depth"], "c": env["sound_speed"], "range": h,
            "first": float(d.min()), "first_db": float(20 * np.log10(amp[np.argmin(d)] / amp.max())), "strongest": float(d[np.argmax(amp)])}


def test_a_weak_precursor_is_not_the_timed_family(iceland_12km):
    """arrival: leading_edge with its 3 dB cap: a first arrival far under the strongest family (here about 10 dB) is not
    what the detector times, so the strongest family's time maps back to the ship's range; the first-arrival map puts it
    ~130 m long. The family ambiguity is in the sigma: at least half the distance between the two maps."""
    s = iceland_12km
    assert s["first_db"] < -6.0 and s["strongest"] - s["first"] > 0.05
    prof = {"depth": s["profile"]["depth"], "speed": s["profile"]["speed"]}
    rec = _record(prof, c=s["c"], window=(11300.0, 12700.0))
    lead = core.LiveRangeMapper(water_depth=s["bed"], target_depth=4.0)
    first = core.LiveRangeMapper(water_depth=s["bed"], target_depth=4.0, arrival="first")
    lead.prepare(rec, 10.0)
    first.prepare(rec, 10.0)
    r_flat = s["c"] * s["strongest"]
    rl, rf = lead.map(r_flat, 12.6), first.map(r_flat, 12.6)          # 12.6 dB: the run's SNR 21.6 over min_snr_db 9
    print(f"Iceland-Faroe 12 km, strongest family: leading_edge {rl[0] - s['range']:+.1f} m (sigma {rl[2]:.1f}), first {rf[0] - s['range']:+.1f} m")
    assert abs(rl[0] - s["range"]) < 15.0
    assert rf[0] - s["range"] > 80.0
    assert rl[2] >= 0.5 * abs(rf[0] - rl[0]) - 1e-6


def test_no_profile_one_speed_and_flat_mode_are_not_mapped():
    """What keeps every chain without a varying profile as before, bit for bit: the mapper does not even build."""
    for rec in (_record(None), _record({"depth": [0.0, 100.0], "speed": [1500.0, 1500.0]}), _record({"depth": [5.0], "speed": [1500.0]})):
        m = core.LiveRangeMapper(water_depth=100.0)
        assert not m.prepare(rec, 10.0) and m.builds == 0
        assert m.map(12000.0) == (12000.0, 0.0, 0.0, "off")
    m = core.LiveRangeMapper("flat", water_depth=100.0)
    assert not m.prepare(_record(SUMMER), 10.0) and m.builds == 0


def test_table_is_built_once_per_profile_depth_and_window():
    m = core.LiveRangeMapper(water_depth=100.0)
    for z in (10.0, 10.1, 9.9):                      # within the 0.5 m depth quantum
        assert m.prepare(_record(SUMMER, z=z), z)
    assert m.builds == 1
    assert m.prepare(_record(SUMMER, z=20.0), 20.0)
    assert m.prepare(_record(WINTER, c=1480.2), 10.0)
    assert m.builds == 3
    assert m.prepare(_record(SUMMER), 10.0) and m.builds == 3    # back to the first: cached


def test_no_bed_no_table_and_a_shadow_is_said_not_guessed():
    """No bed (none given, none in the record): no table is built on a guess (a table over the deployment file's 100 m was
    wrong by up to 330 m at the 600 and 1000 m sites); the detection stays at the one-speed range, flagged flat_no_bed.
    With a bed far below (5000 m) the summer thermocline bends every ray from 10 m down for good within 12 km: nothing
    comes back to 10 m there, a true shadow, said and not guessed."""
    m = core.LiveRangeMapper()
    assert m.prepare(_record(SUMMER), 10.0, float("nan")) and m.builds == 0 and m.bed_source == ""
    assert m.map(12200.0) == (12200.0, 0.0, 0.0, "flat_no_bed")
    rec = _record(SUMMER, water=100.0)
    assert m.prepare(rec, 10.0, 100.0) and m.bed_source == "record" and m.builds == 1
    deep = core.LiveRangeMapper(water_depth=5000.0)
    assert deep.prepare(_record(SUMMER), 10.0) and deep.bed_source == "config"
    rng, corr, sigma, status = deep.map(12200.0)
    assert status == "flat_shadow" and rng == 12200.0 and corr == 0.0
    lit = core.LiveRangeMapper(water_depth=100.0)
    assert lit.prepare(_record(SUMMER), 10.0)
    assert lit.map(5000.0) == (5000.0, 0.0, 0.0, "flat_outside_table")   # before the window the table was sized for


@pytest.fixture(scope="module")
def sydney_8km():
    """flank_12km_woa_sydney_shelf_summer's water and bed (WOA23 site scene, sonar-h8wx): own rays from 10 m to the ship at
    4 m at 8 km: the first arrival, and the strongest family 31.9 ms after it."""
    from gpusonar import environment as E
    from gpusonar.config import load_scenario_config
    from gpusonar.sim import own_rays
    from gpusonar.sim.bellhop import OceanEnvironment
    env = E.resolve(load_scenario_config("flank_12km_woa_sydney_shelf_summer")["environment"], depth=10.0)
    p, b = env["profile"], env["bottom"]
    oe = OceanEnvironment(depth=env["site_water_depth"], ssp_depth=np.array(p["depth"]), ssp_speed=np.array(p["speed"]),
                          bottom_speed=b["speed"], bottom_density=b["density"], bottom_attenuation=b["attenuation"])
    a = own_rays.arrivals(oe, 5000.0, 10.0, [4.0], [8000.0])
    d, amp = np.asarray(a.delay[0][0]), np.abs(np.asarray(a.amplitude[0][0]))
    return {"profile": p, "bed": env["site_water_depth"], "bottom": b, "c": env["sound_speed"],
            "first": float(d.min()), "strongest": float(d[np.argmax(amp)])}


def test_the_table_maps_the_arrival_the_detector_times(sydney_8km):
    """arrival: leading_edge maps the first arrival within the detection's margin of the strongest family. Margin 0 (the
    strongest only): the strongest family's time maps back to 8 km, where the first-arrival map (arrival: first) puts it
    ~48 m too far; a wide margin is the first-arrival map. Levels from the fan's spreading and the bed's reflection
    (the scene's sediment given as range_mapping.bottom)."""
    s = sydney_8km
    assert s["strongest"] - s["first"] > 0.02                       # a family 20+ ms behind the first arrival
    prof = {"depth": s["profile"]["depth"], "speed": s["profile"]["speed"]}
    rec = _record(prof, c=s["c"], window=(7300.0, 8700.0))
    bottom = {f"bottom_{k}": float(s["bottom"][k]) for k in ("speed", "density", "attenuation")}
    lead = core.LiveRangeMapper(water_depth=s["bed"], target_depth=4.0, **bottom)
    first = core.LiveRangeMapper(water_depth=s["bed"], target_depth=4.0, arrival="first", **bottom)
    lead.prepare(rec, 10.0)
    first.prepare(rec, 10.0)
    r_strong_lead = lead.map(s["c"] * s["strongest"], 0.0)[0]
    r_strong_first = first.map(s["c"] * s["strongest"], 0.0)[0]
    r_first_wide = lead.map(s["c"] * s["first"], 60.0)[0]
    print(f"strongest family mapped: leading_edge(0 dB) {r_strong_lead - 8000.0:+.1f} m, first {r_strong_first - 8000.0:+.1f} m; "
          f"first arrival, 60 dB margin {r_first_wide - 8000.0:+.1f} m")
    assert abs(r_strong_lead - 8000.0) < 10.0
    assert r_strong_first - 8000.0 > 30.0
    assert abs(r_first_wide - 8000.0) < 3.0
    assert first.map(s["c"] * s["first"], 0.0)[0] == pytest.approx(r_first_wide, abs=1e-6)   # first ignores the margin


def test_wrong_profile_sensitivity(own_12km):
    """Climatology instead of the truth (reported, not gated): the summer echo mapped through an upward-refracting
    winter profile, as it is (42 m/s slower than the record says at the array) and anchored to the record's speed there."""
    t1 = own_12km[10.0]["first"]
    winter_anchored = {"depth": WINTER["depth"], "speed": [v + (C_REC - WINTER["speed"][0]) for v in WINTER["speed"]]}
    out = {}
    for name, prof in (("truth", SUMMER), ("winter", WINTER), ("winter_anchored", winter_anchored)):
        m = core.LiveRangeMapper(water_depth=100.0, arrival="first")
        m.prepare(_record(prof), 10.0)
        out[name] = m.map(C_REC * t1)
    print({k: (round(v[0] - 12000.0, 1), v[3]) for k, v in out.items()})
    assert abs(out["truth"][0] - 12000.0) < 3.0
    assert abs(out["winter"][0] - 12000.0) > abs(out["truth"][0] - 12000.0)


# --- the chain --------------------------------------------------------------------------------------------------------


def _hash(reports):
    text = "\n".join(json.dumps({k: v for k, v in r.items() if k != "processing_seconds"}, allow_nan=False) for r in reports)
    return hashlib.sha256(text.encode()).hexdigest()


def _copies(records, profile="keep"):
    out = []
    for r in records:
        c = r.copy()
        if profile != "keep":
            e = c.environment
            e.profile_depth = [] if profile is None else list(profile["depth"])
            e.profile_speed = [] if profile is None else list(profile["speed"])
            c.environment = e
        out.append(c)
    return out


LIVE_THERMO = {"depth": [0.0, 100.0, 200.0], "speed": [1520.0, 1470.0, 1468.0]}   # flank_live_thermocline's water


@pytest.fixture(scope="module")
def thermocline():
    """tests/python/data/scenes/flank_live_thermocline.yaml: a downward-refracting 200 m water, the target at the array's
    60 m depth 800 m away. The scene says `profile_known: false` (its D-353 tests want records without a cast); here the
    simulator writes the cast (the scenario's default since sonar-iiql)."""
    from gpusonar.config import load_yaml
    from gpusonar.sim import run_scenario
    cfg = load_yaml(SCENES / "flank_live_thermocline.yaml")
    cfg["environment"] = {k: v for k, v in cfg["environment"].items() if k != "profile_known"}
    return run_scenario(cfg).records


def _chain(**kw):
    from gpusonar.config import load_yaml
    chain = load_yaml(ROOT / "configs" / "deploy" / "flank_vehicle_elevation.yaml")["chain"]
    # the file's range_mapping (the ship's 4 m) is left out: this scene's target is at the array's depth (the code's default)
    chain = {k: v for k, v in chain.items() if k not in ("sync", "coverage", "elevation", "range_mapping")}
    return dict(chain, backend="host", **{"imaging_profile": {"mode": "off"}, **kw})


def test_simulator_writes_the_profile_and_the_opt_out_writes_none(thermocline):
    from gpusonar.config import load_yaml
    from gpusonar.sim import run_scenario
    e = thermocline[0].environment
    assert list(e.profile_depth) == [0.0, 100.0, 200.0] and list(e.profile_speed) == [1520.0, 1470.0, 1468.0]
    assert not [i for i in core.validate(thermocline[0]).issues if i.field.startswith("environment.profile")]
    cfg = load_yaml(SCENES / "flank_live_thermocline.yaml")
    assert cfg["environment"]["profile_known"] is False
    cfg["pings"] = {"count": 1, "interval": 2.0}
    rec = run_scenario(cfg).records[0]
    assert list(rec.environment.profile_depth) == [] and list(rec.environment.profile_speed) == []
    assert rec.environment.sound_speed == e.sound_speed
    np.testing.assert_array_equal(rec.samples.array, thermocline[0].samples.array)    # only the record's knowledge differs


@pytest.mark.parametrize("engine", ["python", "cpp"])
def test_without_a_varying_profile_the_chain_is_bit_for_bit_as_before(thermocline, engine):
    """(a) A record without a profile, one with a profile of one speed (the record's), and `mode: flat` on the profiled
    record: one report, bit for bit, and no table built."""
    lines = set()
    for records, mode in ((_copies(thermocline, None), "auto"), (_copies(thermocline, {"depth": [0.0, 200.0], "speed": [1490.0, 1490.0]}), "auto"),
                          (_copies(thermocline), "flat")):
        with LiveChain(dict(_chain(range_mapping={"mode": mode}), engine=engine)) as chain:
            reps = chain.run(records)
            assert chain.range_map_builds == 0
        assert all("range_mapping" not in d for r in reps for d in r["detections"])
        lines.add(_hash(reps))
    assert len(lines) == 1


@pytest.mark.parametrize("imaging", ["off", "scene"])
def test_both_engines_map_alike_and_the_map_moves_toward_the_truth(thermocline, imaging):
    """With the profile in the record (the default) both engines report the same mapped ranges, flat ranges and sigmas
    (the plain map's parity tolerances), with one table built; the target (800 m, at the array's depth) is nearer its
    true range than the one-speed chain puts it. With `imaging_profile: scene` (the shipped files' mode) the map is
    imaged through the record's cast too, and the table maps the travel time the map's curved path stands for
    (`range_flat_m` is that time as a one-speed range, 1.6 m from the one-speed map's peak here: the profile map focuses the
    echo elsewhere), so the range does not depend on the path the map assumed."""
    got = {}
    for engine in ("python", "cpp"):
        with LiveChain(dict(_chain(imaging_profile={"mode": imaging}), engine=engine)) as chain:
            got[engine] = chain.run(_copies(thermocline))
            assert chain.range_map_builds == 1
    for a, b in zip(got["python"], got["cpp"]):
        assert len(a["detections"]) == len(b["detections"]) > 0
        for x, y in zip(a["detections"], b["detections"]):
            assert x["range_mapping"] == y["range_mapping"] and x["range_mapping_source"] == y["range_mapping_source"] == "record"
            assert x["range_mapping_depth_m"] == pytest.approx(y["range_mapping_depth_m"]) == pytest.approx(60.0)   # the array's: said
            assert x["range_mapping_depth_interval_m"] == pytest.approx(y["range_mapping_depth_interval_m"])
            for k in ("range_m", "range_flat_m", "range_mapping_sigma_m"):
                if k in x or k in y:
                    assert x[k] == pytest.approx(y[k], abs=0.05), k
    with LiveChain(dict(_chain(range_mapping={"mode": "flat"}), engine="cpp")) as chain:     # imaging off: one speed throughout
        flat = chain.run(_copies(thermocline))
    strongest = lambda r: max(r["detections"], key=lambda d: d["snr_db"])   # noqa: E731
    for m, f in zip(got["cpp"], flat):
        dm, df = strongest(m), strongest(f)
        assert dm["range_mapping"] == "profile" and dm["range_flat_m"] == pytest.approx(df["range_m"], abs=2.0 if imaging == "scene" else 1e-9)
        assert abs(dm["range_m"] - 800.0) < abs(df["range_m"] - 800.0)


def test_an_old_record_file_without_a_profile_loads_and_maps_flat(thermocline, tmp_path):
    """A record written as every record before sonar-iiql (no profile; the schema is 1.1.0 as before: the profile datasets
    were optional since 1.0.0) reads back and gives the one-speed chain's report, bit for bit."""
    path = tmp_path / "old.h5"
    w = core.RecordWriter(str(path))
    for r in _copies(thermocline, None):
        w.write(r)
    w.close()
    import h5py
    with h5py.File(path, "r") as f:
        assert (f.attrs["schema_version_major"], f.attrs["schema_version_minor"]) == (1, 1)
        assert "profile_depth" not in f["pings/00000000/environment"]
    reader = core.RecordReader(str(path))
    back = [reader.read(i) for i in range(len(reader))]
    with LiveChain(dict(_chain(), engine="cpp")) as chain:
        a = chain.run(back)
    with LiveChain(dict(_chain(range_mapping={"mode": "flat"}), engine="cpp")) as chain:
        b = chain.run(_copies(thermocline))
    assert _hash(a) == _hash(b)


def test_program_options_carry_the_section():
    from gpusonar import live
    assert not [k for k in live.program_options(_chain()) if k.startswith("range_mapping")]
    flat = live.program_options(_chain(range_mapping={"mode": "flat", "target_depth_m": 4.0, "depth_interval_m": [2.0, 6.0], "profile_sigma_m_s": 3.0}))
    assert flat["range_mapping"] == "flat" and float(flat["range_mapping_target_depth_m"]) == 4.0
    assert float(flat["range_mapping_profile_sigma_m_s"]) == 3.0
    assert "range_mapping_arrival_margin_db" not in flat                  # 3 dB, the default, is not said
    assert float(live.program_options(_chain(range_mapping={"arrival_margin_db": 6.0}))["range_mapping_arrival_margin_db"]) == 6.0
    with pytest.raises(ValueError, match="range_mapping.mode"):
        LiveChain(_chain(range_mapping={"mode": "on"}))
    with pytest.raises(ValueError, match="unknown key"):
        LiveChain(_chain(range_mapping={"modes": "flat"}))


def test_validator_says_what_is_wrong_with_a_profile():
    def fields(rec):
        return {(i.field, i.severity.name) for i in core.validate(rec).issues if i.field.startswith("environment.profile")}
    assert not fields(_record(SUMMER))                               # 1520.7 m/s at 10 m against 1522: inside 2 m/s
    assert ("environment.profile_speed", "Warning") in fields(_record(SUMMER, c=1490.0))
    assert ("environment.profile_depth", "Warning") in fields(_record({"depth": [-5.0, 100.0], "speed": [1500.0, 1490.0]}, c=1499.0))
    assert ("environment.profile_speed", "Error") in fields(_record({"depth": [0.0, 100.0], "speed": [1500.0, float("nan")]}))
