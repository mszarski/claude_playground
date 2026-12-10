"""The live chain's map through a depth-only sound-speed profile (D-353, sonar-87rm).

The offline imaging path images through a profile since D-332 (recon/profile.py, the kernel's BpProfileTable). The live
chain now does too, in both engines, with tables from one C++ builder (libs/live imaging_profile.hpp, the port of
recon/profile.py `profile_table` on libs/sim's refracted first-arrival solver; core.LiveImagingProfile). Here: the port
against the Python function, the chain's sizing and cache, the option's resolution, and that the option acts and helps
on a thermocline scene for a forward-looking line array and for the long-range face (the scenes are test data under
tests/python/data/scenes, each with an isovelocity twin). The two engines' equality is in test_live_cpp.py.
"""

import json
import pathlib

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import live
from gpusonar.live import LiveChain
from gpusonar.recon.profile import profile_table
from gpusonar.sim.refraction import ANGLE_GRID

core = gs.core
SCENES = pathlib.Path(__file__).resolve().parent / "data" / "scenes"
FLS_PROFILE = {"depth": [0.0, 18.0, 25.0, 60.0], "speed": [1512.0, 1512.3, 1497.3, 1497.0]}


def test_the_angle_grid_is_the_simulators():
    """sim/refraction.py `_angle_grid` in C++: 2963 of its 2965 angles to the bit; two of the 90 near-horizontal ones
    differ by one unit in the last place (2e-16 relative: NumPy's power against the C library's pow, measured). The
    grid only brackets roots, which are closed on the formula: the tables below are equal to the bit all the same."""
    got = np.asarray(core.live_refracted_angle_grid())
    assert got.shape == ANGLE_GRID.shape
    assert np.count_nonzero(got != ANGLE_GRID) <= 2
    np.testing.assert_allclose(got, ANGLE_GRID, rtol=4.5e-16, atol=0.0)


@pytest.mark.parametrize("case", ["two_depths", "many_depths", "no_bed_short_profile"])
def test_the_cpp_profile_table_is_recon_profiles(case):
    """libs/live profile_table against recon/profile.py profile_table: the tables to the bit (NaN where Python has
    NaN), every scalar equal, the angle margin to float rounding (NumPy's arcsin against the C library's)."""
    if case == "two_depths":           # the FLS thermocline: a table at each of two exact sensor depths
        prof, wd, zs, c, r, span = FLS_PROFILE, 60.0, [24.0, 23.9, 24.0], 1499.443, 250.0, (20.0, 30.0)
    elif case == "many_depths":        # more than 16 distinct depths: nodes dzs apart, linear between
        prof, wd, zs, c, r, span = FLS_PROFILE, 60.0, list(np.linspace(23.0, 24.0, 20)), 1499.443, 60.0, (24.0, 24.5)
    else:                              # one knot below the surface, no bed: the knots continued as LayeredProfile does
        prof, wd, zs, c, r, span = {"depth": [10.0, 80.0], "speed": [1480.0, 1500.0]}, None, [40.0], 1488.6, 400.0, (39.0, 41.0)
    want = profile_table(dict(prof, water_depth=wd) if wd is not None else prof, zs, c, r, span)
    got = core.live_profile_table(prof["depth"], prof["speed"], float("nan") if wd is None else wd, zs, c, r, span[0], span[1])
    assert set(got) == set(want)
    for key in ("excess", "dsin"):
        assert got[key].shape == want[key].shape and got[key].dtype == want[key].dtype
        assert np.array_equal(got[key], want[key], equal_nan=True), key
        assert np.isfinite(got[key]).mean() > 0.5, key
    for key in ("zs0", "dzs", "z0", "dz", "r0", "dr", "c_ref", "knot_z", "knot_c") + (("zs_nodes",) if "zs_nodes" in want else ()):
        assert got[key] == want[key], key
    assert got["angle_margin"] == pytest.approx(want["angle_margin"], rel=1e-6)


def _record(z=24.0, vz=0.0):
    from gpusonar.sonar import SonarModel
    sonar = SonarModel.load("fls_120k", {"receive": {"kind": "baseband", "sample_rate": 40.0e+3, "window": {"range": [100.0, 120.0]}}})
    from gpusonar.sim import make_pose
    return sonar.make_record(make_pose(position=(0.0, 0.0, z), velocity=(2.0, 0.0, vz)), environment={"sound_speed": 1499.443})


def _points(record, ranges=(100.0, 150.0)):
    o = record.rx_positions().mean(axis=0)
    return np.array([o + [r * np.cos(b), r * np.sin(b), 0.0] for r in ranges for b in np.radians([-20.0, 0.0, 20.0])])


def test_the_chains_tables_are_cached_sized_outwards_and_follow_surface_z():
    rec = _record()
    pts = _points(rec)
    p = core.LiveImagingProfile(FLS_PROFILE["depth"], FLS_PROFILE["speed"], 60.0, 0.0)
    a = p.table(rec, pts)
    b = p.table(rec, pts + 1e-9)           # rounding of the geometry: the same table
    assert p.builds == 1 and np.array_equal(a["excess"], b["excess"], equal_nan=True)
    # a still platform: one table at the array's depth and one at the transmitter's (0.1 m below), as recon/profile.py
    assert a["zs_nodes"] == pytest.approx([24.0, 24.1], abs=1e-9)
    assert a["z0"] <= 24.0 - 0.025 and a["z0"] + (a["excess"].shape[1] - 1) * a["dz"] >= 24.0 + 0.025
    assert a["dr"] * (a["excess"].shape[2] - 1) >= 150.0 + 0.5
    # the same water 2 m lower in the record's frame (elevation.surface_z = 2): the tables move with it
    q = core.LiveImagingProfile(FLS_PROFILE["depth"], FLS_PROFILE["speed"], 60.0, 2.0)
    rec2 = _record(z=26.0)
    c = q.table(rec2, _points(rec2))
    assert c["zs_nodes"] == pytest.approx([26.0, 26.1], abs=1e-9) and c["knot_z"] == pytest.approx([v + 2.0 for v in a["knot_z"]])
    assert np.array_equal(c["excess"], a["excess"], equal_nan=True)


def test_a_receiver_moving_vertically_gets_sensor_depths_dzs_apart():
    """recon/profile.py would list the two ends of the receiver's vertical travel as exact depths, which the kernel then
    misses between them (a sensor must be within 1e-4 m of an exact depth): the chain interpolates instead."""
    rec = _record(vz=0.5)
    t = core.LiveImagingProfile(FLS_PROFILE["depth"], FLS_PROFILE["speed"], 60.0, 0.0).table(rec, _points(rec))
    assert "zs_nodes" not in t and t["dzs"] == pytest.approx(0.02)
    assert t["zs0"] == pytest.approx(24.0, abs=1e-9) and t["zs0"] + (t["excess"].shape[0] - 1) * t["dzs"] >= 24.0 + 0.5 * 0.2


def test_the_option_resolves_alike_in_both_engines():
    base = live._merge(live.DEFAULTS, {})
    ssp = {"depth": [0.0, 100.0], "speed": [1500.0, 1490.0]}
    assert live.imaging_profile_choice(base) is None                                        # no profile: off
    assert live.imaging_profile_choice(dict(base, imaging_profile={"mode": "scene"})) is None   # scene without static ssp: awaits record cast
    got = live.imaging_profile_choice(dict(base, imaging_profile={"ssp": ssp}))
    assert got == {"depth": [0.0, 100.0], "speed": [1500.0, 1490.0], "water_depth": None, "surface_z": 0.0,
                   "anchor_local": True, "anchor_decay_m": 0.0}
    el = dict(base, elevation={"ssp": ssp, "surface_z": 1.5, "water_depth": 180.0})
    assert live.imaging_profile_choice(el) is None                                            # auto: elevation.ssp alone, off
    assert live.imaging_profile_choice(dict(el, imaging_profile={"mode": "on"}))["surface_z"] == 1.5   # on: elevation.ssp
    scene_el = live.imaging_profile_choice(dict(el, imaging_profile={"mode": "scene"}))
    assert scene_el["surface_z"] == 1.5 and scene_el["water_depth"] == 180.0                  # scene: elevation.ssp + elevation.water_depth
    assert live.imaging_profile_choice(dict(el, imaging_profile={"mode": "off"})) is None     # the chain before D-353
    assert live.imaging_profile_choice(dict(el, beamformer="farfield", imaging_profile={"ssp": ssp})) is None   # auto: cannot act
    assert live.imaging_profile_choice(dict(el, beamformer="farfield", imaging_profile={"mode": "scene"})) is None
    assert live.imaging_profile_choice(dict(el, doppler={"mode": "sweep_bank"}, imaging_profile={"mode": "scene"})) is None
    for bad, match in ((dict(base, imaging_profile={"mode": "on"}), "no profile"),
                       (dict(el, beamformer="farfield", imaging_profile={"mode": "on"}), "backprojection"),
                       (dict(base, imaging_profile={"mode": "maybe"}), "auto, on, off or scene"),
                       (dict(base, imaging_profile={"ssp": ssp, "water_depth_m": -1.0}), "water_depth_m"),
                       (dict(base, imaging_profile={"ssp": ssp, "anchor_decay_m": -1.0}), "anchor_decay_m")):
        with pytest.raises(ValueError, match=match):
            live.imaging_profile_choice(bad)
        with pytest.raises(ValueError):
            core.LiveChainCpp(live.cpp_chain_options(bad)) if "maybe" not in str(bad) else live.cpp_chain_options(bad)
    with pytest.raises(ValueError, match="imaging_profile.mod"):
        LiveChain({"imaging_profile": {"mod": "on"}})
    # said to the C++ chain only when not the default, so that every other options line is as before
    assert not any(k.startswith("imaging_profile") for k in live.cpp_chain_options({}))
    o = live.cpp_chain_options({"imaging_profile": {"mode": "off", "ssp": ssp, "water_depth_m": 120.0}})
    assert (o["imaging_profile"], o["imaging_profile_ssp_depth"], o["imaging_profile_water_depth_m"]) == ("off", [0.0, 100.0], 120.0)
    for cfg in ({}, {"imaging_profile": {"mode": "scene"}},
                {"elevation": {"ssp": ssp}}, {"elevation": {"ssp": ssp}, "imaging_profile": {"mode": "off"}},
                {"elevation": {"ssp": ssp}, "imaging_profile": {"mode": "on"}},
                {"elevation": {"ssp": ssp, "water_depth": 180.0}, "imaging_profile": {"mode": "scene"}},
                {"imaging_profile": {"ssp": ssp}}, {"imaging_profile": {"mode": "scene", "ssp": ssp}},
                {"imaging_profile": {"ssp": ssp}, "doppler": {"mode": "sweep_bank"}},
                {"imaging_profile": {"mode": "scene", "ssp": ssp}, "doppler": {"mode": "sweep_bank"}},
                {"imaging_profile": {"mode": "scene", "ssp": ssp}, "beamformer": "farfield"}):
        want = live.imaging_profile_choice(live._merge(live.DEFAULTS, cfg)) is not None
        assert core.LiveChainCpp(live.cpp_chain_options(cfg)).imaging_profile == want, cfg
        with LiveChain(dict(cfg, engine="python")) as py_ch:
            assert py_ch.imaging_profile == want, cfg


DEPLOY = pathlib.Path(__file__).resolve().parents[2] / "configs" / "deploy"
SCENE_DEPLOY_FILES = {
    "fls_120k", "fls_170k", "fls_300k", "fls_330k", "fls_330k_3d",
    "fls_400k", "fls_750k", "l12_5d", "p4_2v", "flank_elevation_rehearsal",
}


def test_no_shipped_deployment_file_images_through_a_profile_by_default():
    """D-362: all shipped backprojection deployment files enable `imaging_profile: {mode: scene}` uniformly (owner 2026-12-06).
    Files without a static `ssp` / `elevation.ssp` stay inactive (`False`, 0 ULP one-speed) on isovelocity records without a
    cast and activate (`True`) once a scene/cast/record profile arrives; the seven 12 km face files with `elevation.ssp`
    image through `elevation.ssp` (`< 8.85 km` refracted, `> 8.85 km` 0 ULP one-speed fallback)."""
    from gpusonar.config import load_yaml
    with_profile = []
    for path in sorted(DEPLOY.glob("*.yaml")):
        chain = load_yaml(path).get("chain") or {}
        has_el_ssp = bool((chain.get("elevation") or {}).get("ssp"))
        if has_el_ssp:
            with_profile.append(path.stem)
        assert chain.get("imaging_profile") == {"mode": "scene"}, path.stem
        merged = live._merge(live.DEFAULTS, chain)
        o = live.cpp_chain_options(chain, live.sync_reference(chain))
        text = json.loads(core.live_options_from_text("".join(f"{k}={v}\n" for k, v in live.program_options(chain).items())))
        want_static = has_el_ssp
        assert (live.imaging_profile_choice(merged) is not None) == want_static, path.stem
        assert o["imaging_profile"] == "scene", path.stem
        assert text["imaging_profile"] == "scene", path.stem
        o_nosync = dict(o)
        o_nosync.pop("sync", None)
        assert core.LiveChainCpp(o_nosync).imaging_profile is want_static, path.stem
    assert with_profile == ["flank_vehicle_3x40", "flank_vehicle_3x40_2ring", "flank_vehicle_3x40_4ring", "flank_vehicle_3x40_8k",
                            "flank_vehicle_3x40_ss5", "flank_vehicle_elevation", "flank_vehicle_elevation_ss5"]

    # Shipped mode: "scene" file stays False on isovelocity records without a cast, and activates True once a record cast arrives
    # when imaging_profile.record_profile is true. Since the wave-10 integration (the owner, 2026-12-09) record_profile is
    # false by default: the shipped file then ignores the record's cast (held below), so the record-cast case sets it.
    fls_chain = dict(load_yaml(DEPLOY / "fls_120k.yaml")["chain"], backend="host", bearings_deg=[-10.0, 20.0, 1.0])
    rec_iso = _record()
    rec_cast = _record()
    env = rec_cast.environment
    env.profile_depth = list(FLS_PROFILE["depth"])
    env.profile_speed = list(FLS_PROFILE["speed"])
    env.water_depth = 60.0
    rec_cast.environment = env
    for eng in ("python", "cpp"):
        with LiveChain(dict(fls_chain, engine=eng, imaging_profile=dict(fls_chain["imaging_profile"], record_profile=False))) as ch:
            ch.process(rec_cast.copy())
            assert ch.imaging_profile is False and ch.imaging_table_builds == 0
        with LiveChain(dict(fls_chain, engine=eng)) as ch:                     # default (sonar-gb8x): record cast imaged through
            assert ch.imaging_profile is False
            rep_iso = ch.process(rec_iso.copy())
            assert ch.imaging_profile is False and ch.imaging_table_builds == 0
            assert "imaging_fallback_pixels" not in rep_iso
            rep_cast = ch.process(rec_cast.copy())
            assert ch.imaging_profile is True and ch.imaging_table_builds == 1
            assert "imaging_fallback_pixels" in rep_cast


def test_anchoring_takes_out_a_climatologys_absolute_offset():
    """A profile 12 m/s faster everywhere than the water the record measured (a climatology's offset): anchored at the
    array (the default, anchor_local), its tables are the true profile's to float rounding; not anchored, the straight
    part and the excess disagree by the offset over every range (the 1000.19 -> 1007.12 m of D-353's first measurement)."""
    rec = _record()
    pts = _points(rec)
    true = core.LiveImagingProfile(FLS_PROFILE["depth"], FLS_PROFILE["speed"], 60.0, 0.0).table(rec, pts)
    fast = [v + 12.0 for v in FLS_PROFILE["speed"]]
    anchored = core.LiveImagingProfile(FLS_PROFILE["depth"], fast, 60.0, 0.0).table(rec, pts)
    loose = core.LiveImagingProfile(FLS_PROFILE["depth"], fast, 60.0, 0.0, False).table(rec, pts)
    i = int(round(150.0 / true["dr"]))
    assert abs(loose["excess"][0, 2, i]) > 5e-4                     # 12 m/s over 150 m: about 0.8 ms one way
    np.testing.assert_allclose(anchored["excess"], true["excess"], atol=2e-9)     # below D-06's 1 degree at 120 kHz
    own = int(np.argmin(np.abs(np.asarray(anchored["knot_z"]) - 24.0)))
    assert anchored["knot_z"][own] == pytest.approx(24.0, abs=1e-9) and anchored["knot_c"][own] == pytest.approx(1499.443)


def test_a_shadow_zone_keeps_the_one_speed_map_and_is_counted():
    """No boundary-free path (beyond 183 m at the FLS's 24 m in the thermocline, D-332): the tables hold the straight
    line there instead of NaN (the kernel dropped such a pixel before), and the points are counted."""
    rec = _record()
    p = core.LiveImagingProfile(FLS_PROFILE["depth"], FLS_PROFILE["speed"], 60.0, 0.0)
    near, far = _points(rec, (100.0, 150.0)), _points(rec, (230.0, 260.0))
    t = p.table(rec, np.vstack([near, far]))
    assert np.isfinite(t["excess"]).all() and np.isfinite(t["dsin"]).all()
    assert p.fallbacks(rec, near) == 0 and p.fallbacks(rec, far) == len(far)


# --- the option acts and helps (the Python engine; test_live_cpp.py holds the C++ engine to it) -----------------------

def _scene(name):
    from gpusonar.sim import run_scenario
    return run_scenario(str(SCENES / f"{name}.yaml")).records


def _first_echo(report, bearing_deg, gate_deg=1.0):
    """The nearest detection within `gate_deg` of the target's bearing: the direct path's echo (the later ones on that
    bearing are the bounce paths)."""
    near = [d for d in report["detections"] if abs(d["bearing_deg"] - bearing_deg) < gate_deg]
    return min(near, key=lambda d: d["range_m"])


def _run(chain, records):
    with LiveChain(dict(chain, engine="python")) as c:
        return c.run([r.copy() for r in records])


def test_fls_the_profile_puts_the_echo_back_where_the_isovelocity_twin_has_it():
    """fls_120k_live_thermocline against its isovelocity twin (the same scene in water of the sonar's speed): the
    sphere at the sonar's depth, 150 m out at 15 degrees, through the shipped FLS chain (configs/deploy/fls_120k.yaml).
    At the record's one speed the direct echo is placed short and at a smaller bearing (its path arcs through faster
    water above and arrives about 6 degrees from above); through the profile it is put back. Measured (ours, three
    pings): range error against the twin -0.39 m one-speed on every ping, -0.11 to -0.15 m through the profile; bearing -0.09 deg
    against -0.01 deg or less. The residual is not traced further (the transmitter 0.1 m below the array, the twin's own
    rounding)."""
    from gpusonar.config import load_yaml
    chain = dict(load_yaml(pathlib.Path(__file__).resolve().parents[2] / "configs" / "deploy" / "fls_120k.yaml")["chain"],
                 backend="host", bearings_deg=[-10.0, 40.0, 0.4])
    twin = _run(chain, _scene("fls_120k_live_thermocline_iso"))
    thermo = _scene("fls_120k_live_thermocline")
    off = _run(dict(chain, imaging_profile={"mode": "off", "ssp": FLS_PROFILE, "water_depth_m": 60.0}), thermo)
    on = _run(dict(chain, imaging_profile={"ssp": FLS_PROFILE, "water_depth_m": 60.0}), thermo)
    err = {"off": [], "on": []}
    for t, o, n in zip(twin, off, on):
        ref = _first_echo(t, 15.0)
        for name, rep in (("off", o), ("on", n)):
            d = _first_echo(rep, ref["bearing_deg"])
            err[name].append((d["range_m"] - ref["range_m"], d["bearing_deg"] - ref["bearing_deg"]))
    off_r, on_r = max(abs(e[0]) for e in err["off"]), max(abs(e[0]) for e in err["on"])
    off_b, on_b = max(abs(e[1]) for e in err["off"]), max(abs(e[1]) for e in err["on"])
    assert off_r > 0.3 and on_r < 0.2 and off_r - on_r > 0.2, err                  # measurably better in range
    assert on_b <= off_b and on_b < 0.03, err                                       # and no worse (better) in bearing


LONG_PROFILE = {"depth": [0.0, 50.0, 100.0, 150.0, 200.0], "speed": [1520.0, 1495.0, 1470.0, 1469.0, 1468.0]}


def test_long_range_the_profile_puts_the_echo_back_where_the_isovelocity_twin_has_it():
    """flank_live_thermocline against its twin: the three-row face at 60 m in a -0.5 /s gradient, a point at its own
    depth 800 m out at 30 degrees, through the shipped face file's chain (configs/deploy/flank_vehicle_elevation.yaml)
    without the board synchronisation (the pings are simulated synchronous), the coverage picture and the elevation
    stage (which reports a range of its own, so the map's range would not show; D-353 states that interaction), the
    profile given as imaging_profile.ssp. Measured (ours): range error against the twin -3.94 m one-speed, -0.02 m
    through the profile; bearing -0.62 deg against +0.16 deg."""
    from gpusonar.config import load_yaml
    chain = load_yaml(pathlib.Path(__file__).resolve().parents[2] / "configs" / "deploy" / "flank_vehicle_elevation.yaml")["chain"]
    chain = {k: v for k, v in chain.items() if k not in ("sync", "coverage", "elevation")}
    chain["backend"] = "host"
    ip = {"ssp": LONG_PROFILE, "water_depth_m": 200.0}
    twin = _run(dict(chain, imaging_profile=dict(ip, mode="off")), _scene("flank_live_thermocline_iso"))
    thermo = _scene("flank_live_thermocline")
    off = _run(dict(chain, imaging_profile=dict(ip, mode="off")), thermo)
    on = _run(dict(chain, imaging_profile=ip), thermo)
    for t, o, n in zip(twin, off, on):
        ref = _first_echo(t, 29.5, gate_deg=2.0)
        d_off, d_on = _first_echo(o, ref["bearing_deg"], 2.0), _first_echo(n, ref["bearing_deg"], 2.0)
        r_off, r_on = d_off["range_m"] - ref["range_m"], d_on["range_m"] - ref["range_m"]
        b_off, b_on = d_off["bearing_deg"] - ref["bearing_deg"], d_on["bearing_deg"] - ref["bearing_deg"]
        assert abs(r_off) > 3.0 and abs(r_on) < 0.3, (r_off, r_on)
        assert abs(b_off) > 0.4 and abs(b_on) < 0.5 * abs(b_off), (b_off, b_on)


def test_the_climatologys_offset_and_a_shadow_zone_through_the_chain():
    """Through the chain (Python engine; test_live_cpp.py holds the C++ one equal): flank_live_thermocline imaged
    through its profile made 12 m/s too fast everywhere lands where the true profile puts it when anchored (the default)
    and 6.4 m long when not (measured: 806.42 against 800.01 m; the twin 800.00 m); and the FLS scene's window beyond
    the 183 m shadow boundary keeps a map (before: the kernel dropped those points, the map was 0 there), its points
    counted on the report line."""
    from gpusonar.config import load_yaml
    chain = load_yaml(DEPLOY / "flank_vehicle_elevation.yaml")["chain"]
    chain = {k: v for k, v in chain.items() if k not in ("sync", "coverage", "elevation")}
    chain["backend"] = "host"
    fast = {"depth": LONG_PROFILE["depth"], "speed": [v + 12.0 for v in LONG_PROFILE["speed"]]}
    thermo = _scene("flank_live_thermocline")
    twin = _first_echo(_run(chain, _scene("flank_live_thermocline_iso"))[0], 29.5, 2.0)["range_m"]
    anchored = _first_echo(_run(dict(chain, imaging_profile={"ssp": fast, "water_depth_m": 200.0}), thermo)[0], 29.5, 2.0)["range_m"]
    loose = _first_echo(_run(dict(chain, imaging_profile={"ssp": fast, "water_depth_m": 200.0, "anchor_local": False}), thermo)[0],
                        29.5, 2.0)["range_m"]
    assert abs(anchored - twin) < 0.3 and loose - twin > 5.0, (twin, anchored, loose)
    fls_chain = dict(load_yaml(DEPLOY / "fls_120k.yaml")["chain"], backend="host", bearings_deg=[-10.0, 40.0, 0.4],
                     imaging_profile={"ssp": FLS_PROFILE, "water_depth_m": 60.0})
    with LiveChain(dict(fls_chain, engine="cpp")) as c:
        rep = c.process(_scene("fls_120k_live_thermocline")[0])
        power, ranges, _ = c._cpp.last_map()
    beyond = power[:, np.asarray(ranges) > 185.0]
    assert beyond.size and np.all(beyond > 0.0)
    assert rep["imaging_fallback_pixels"] > 0


def test_with_the_elevation_stage_the_maps_range_and_bearing_are_reported():
    """The face file's chain with its elevation stage, mode on (elevation.ssp): the map's range correction reaches the
    report and its bearing is not turned a second time by the elevation's cone correction. Measured against the twin
    (the same chain, off, in isovelocity water): range -2.38 m off, +0.01 m on; bearing +0.17 deg off, +0.20 deg on
    (before this fix +0.50 deg and -2.38 m on)."""
    from gpusonar.config import load_yaml
    chain = load_yaml(DEPLOY / "flank_vehicle_elevation.yaml")["chain"]
    chain = {k: v for k, v in chain.items() if k not in ("sync", "coverage")}
    chain["backend"] = "host"
    chain["elevation"] = dict(chain["elevation"], ssp=LONG_PROFILE)
    twin = _first_echo(_run(dict(chain, imaging_profile={"mode": "off"}), _scene("flank_live_thermocline_iso"))[0], 29.5, 2.0)
    thermo = _scene("flank_live_thermocline")
    off = _first_echo(_run(dict(chain, imaging_profile={"mode": "off"}), thermo)[0], 29.5, 2.0)
    on = _first_echo(_run(dict(chain, imaging_profile={"mode": "on", "water_depth_m": 200.0}), thermo)[0], 29.5, 2.0)
    assert off["range_m"] - twin["range_m"] < -2.0 and abs(on["range_m"] - twin["range_m"]) < 0.3
    assert abs(on["bearing_deg"] - twin["bearing_deg"]) < 0.3 and "cone_bearing_deg" not in on and "cone_bearing_deg" in off
    assert on.get("depth_m") is not None


@pytest.mark.parametrize(
    "rpy_deg,vz,bistatic_arm,water_depth,r_max,expect_fallback",
    [
        ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0), 60.0, 120.0, False),      # level, 0% shadow fallback
        ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0), 60.0, 220.0, True),       # level, crosses 183 m shadow zone (partial fallback)
        ((5.0, -2.5, 33.0), 0.0, (0.0, 0.0, 0.0), 26.5, 50.0, True),      # rolled + pitched + yawed across shallow bed
        ((3.5, 1.8, -20.0), 0.25, (0.0, 0.0, 0.0), 25.2, 45.0, True),     # rolled + pitched + vertical receiver motion (allow_exact=False)
        ((-4.0, 2.2, 15.0), -0.22, (1.8, -0.9, 1.1), 25.5, 45.0, True),   # bistatic + tilted + diving
        ((12.0, -8.0, 0.0), 0.0, (0.0, 0.0, 0.0), 24.5, 40.0, True),      # shallow bed: large fraction of fan below bottom
    ],
)
def test_table_for_grid_and_fallbacks_for_grid_exact_parity_across_attitudes(
    rpy_deg, vz, bistatic_arm, water_depth, r_max, expect_fallback
):
    """sonar-cqy6: O(n_b) `table_for_grid` and block-culled `fallbacks_for_grid` match full-point `table(record, pts)`
    and `fallbacks(record, pts)` to 0 ULP / exact integer `==` across level, rolled, pitched, vertically moving, and
    bistatic platforms, with 0%, partial, and heavy shadow/boundary fallback."""
    from gpusonar.recon import fls as _fls

    rec = _record(z=24.0, vz=vz)
    g = rec.geometry
    rpy_rad = tuple(float(np.radians(a)) for a in rpy_deg)
    tx_p, rx_p = g.tx_pose, g.rx_pose
    tx_p.rpy = rpy_rad
    rx_p.rpy = rpy_rad
    g.tx_pose, g.rx_pose = tx_p, rx_p
    if any(v != 0.0 for v in bistatic_arm):
        tx_el = g.tx
        tx_el.lever_arm = bistatic_arm
        g.tx = tx_el
    rec.geometry = g

    bearings = np.radians(np.linspace(-35.0, 35.0, 71))
    fine_r = np.linspace(15.0, r_max, 512)
    all_pos = rec.rx_positions()
    _, forward, _, _ = _fls.array_frame(rec)
    origin = all_pos.mean(axis=0)
    _, _, vt = np.linalg.svd(all_pos - origin, full_matrices=False)
    across = vt[0] - forward * (vt[0] @ forward)
    across /= np.linalg.norm(across)
    if (all_pos[-1] - all_pos[0]) @ across < 0:
        across = -across
    dirs = np.cos(bearings)[:, None] * forward[None, :] + np.sin(bearings)[:, None] * across[None, :]
    pts = _fls.polar_points(origin, forward, across, fine_r, bearings).reshape(-1, 3)

    prof_pts = core.LiveImagingProfile(FLS_PROFILE["depth"], FLS_PROFILE["speed"], water_depth=water_depth)
    prof_grid = core.LiveImagingProfile(FLS_PROFILE["depth"], FLS_PROFILE["speed"], water_depth=water_depth)

    t_pts = prof_pts.table(rec, pts)
    t_grid = prof_grid.table_for_grid(rec, origin, dirs, fine_r.tolist())
    assert prof_pts.builds == 1 and prof_grid.builds == 1
    assert set(t_pts) == set(t_grid)
    for k in ("excess", "dsin"):
        assert np.array_equal(t_grid[k], t_pts[k], equal_nan=True), k
    for k in set(t_pts) - {"excess", "dsin"}:
        assert t_grid[k] == t_pts[k], k

    fb_pts = prof_pts.fallbacks(rec, pts)
    fb_grid = prof_grid.fallbacks_for_grid(rec, origin, dirs, fine_r.tolist())
    assert fb_grid == fb_pts
    if expect_fallback:
        assert fb_grid > 0
    else:
        assert fb_grid == 0


def test_multithreaded_profile_table_build_bit_identical_to_python_reference():
    """sonar-cqy6: flattened `(izs, iz)` parallel table build in `refraction.cpp` / `imaging_profile.cpp` produces
    bit-for-bit identical `excess` and `dsin` arrays to `recon/profile.py` across multiple sensor-depth slices."""
    zs = [23.6, 23.8, 24.0, 24.2]
    want = profile_table(dict(FLS_PROFILE, water_depth=60.0), zs, 1502.5, 80.0, (22.5, 25.5))
    got = core.live_profile_table(FLS_PROFILE["depth"], FLS_PROFILE["speed"], 60.0, zs, 1502.5, 80.0, 22.5, 25.5)
    assert np.array_equal(got["excess"], want["excess"], equal_nan=True)
    assert np.array_equal(got["dsin"], want["dsin"], equal_nan=True)


@pytest.mark.skipif(not core.cuda_available(), reason="CUDA device required for resident and CUDA Graph profile tests")
def test_cuda_resident_and_cuda_graph_imaging_profile_exact_parity(monkeypatch):
    """sonar-cqy6: on `backend='cuda'`, `LiveGpuMapRunner` (`cuda_graph=False` and `cuda_graph=True`) produces 0-ULP
    bit-identical fine power maps and cell powers to non-resident `core.backproject(..., refraction=table)`, and both
    Python and C++ `LiveChain` engines produce identical detections, fallback counts, `kDLCUDA` `fine_power_dlpack()`
    views, and steady-state `cuda_graph_launches` increments (including re-capture when sensor depth changes), matching
    the D-353 non-resident `map_of(record)` path."""
    from gpusonar.config import load_yaml
    from gpusonar.recon import fls as _fls

    # 1. Direct 0-ULP bit-for-bit check against core.backproject(..., refraction=table) on a rolled platform
    rec = _scene("fls_120k_live_thermocline")[0].copy()
    g = rec.geometry
    tx_p, rx_p = g.tx_pose, g.rx_pose
    tx_p.rpy = (0.04, -0.02, 0.25)
    rx_p.rpy = (0.04, -0.02, 0.25)
    g.tx_pose, g.rx_pose = tx_p, rx_p
    rec.geometry = g
    _fls.prepare([rec], backend=core.Backend.Cuda)

    bearings = np.radians(np.linspace(-20.0, 20.0, 41))
    n_cells, cell_samples, skip = 64, 4, 3
    fine_r = np.linspace(30.0, 210.0, n_cells * cell_samples)

    all_pos = rec.rx_positions()
    _, forward, _, _ = _fls.array_frame(rec)
    origin = all_pos.mean(axis=0)
    _, _, vt = np.linalg.svd(all_pos - origin, full_matrices=False)
    across = vt[0] - forward * (vt[0] @ forward)
    across /= np.linalg.norm(across)
    if (all_pos[-1] - all_pos[0]) @ across < 0:
        across = -across
    pts = _fls.polar_points(origin, forward, across, fine_r, bearings)
    weights = [_fls.aperture_weights(rec, "hann", all_pos).tolist()]

    img_ref = core.LiveImagingProfile(FLS_PROFILE["depth"], FLS_PROFILE["speed"], water_depth=60.0)
    tbl = img_ref.table(rec, pts.reshape(-1, 3))
    fb_ref = img_ref.fallbacks(rec, pts.reshape(-1, 3))
    cpx_ref = core.backproject([rec], pts.reshape(-1, 3), interp="linear", weights=weights, backend=core.Backend.Cuda,
                               refraction=tbl).reshape(pts.shape[:2]).T
    fine_ref = np.float32(cpx_ref.real * cpx_ref.real + cpx_ref.imag * cpx_ref.imag)
    cells_ref = np.float32(fine_ref.reshape(len(bearings), n_cells, cell_samples).astype(np.float64).mean(axis=2))[:, skip:]

    for use_graph in (False, True):
        runner = core.LiveImagingProfile(FLS_PROFILE["depth"], FLS_PROFILE["speed"], water_depth=60.0)
        gpu_runner = core.LiveGpuMapRunner(core.Backend.Cuda, 0)
        for p_idx in range(3):
            pwr_got, fb_got = gpu_runner.run([rec], bearings.tolist(), fine_r.tolist(), n_cells, cell_samples, skip,
                                             True, False, use_graph, runner)
            fine_got = gpu_runner.download_fine()
            assert fb_got == fb_ref
            np.testing.assert_array_equal(fine_got, fine_ref[:, skip * cell_samples:])
            np.testing.assert_array_equal(pwr_got, cells_ref)
            if use_graph:
                assert gpu_runner.cuda_graph_launches == p_idx

    # 2. Full LiveChain parity vs D-353 non-resident baseline across engines & cuda_graph + depth step re-capture
    base_cfg = load_yaml(DEPLOY / "flank_vehicle_elevation.yaml")["chain"]
    base_cfg = {k: v for k, v in base_cfg.items() if k not in ("sync", "coverage")}
    base_cfg["elevation"] = dict(base_cfg["elevation"], ssp=LONG_PROFILE)
    base_cfg["imaging_profile"] = {"mode": "on", "water_depth_m": 200.0}
    thermo_pings = _scene("flank_live_thermocline")

    monkeypatch.setenv("GPUSONAR_LIVE_NONRESIDENT_PROFILE", "d353")
    with LiveChain(dict(base_cfg, engine="cpp", backend="cuda", cuda_graph=False, doa="map")) as ch_d353:
        rep_d353 = ch_d353.process(thermo_pings[0].copy())
        pwr_d353 = ch_d353.last["power"].copy()
    monkeypatch.delenv("GPUSONAR_LIVE_NONRESIDENT_PROFILE", raising=False)

    reports = {}
    for eng in ("cpp", "python"):
        for use_graph in (False, True):
            cfg = dict(base_cfg, engine=eng, backend="cuda", cuda_graph=use_graph, doa="map")
            with LiveChain(cfg) as ch:
                reps = []
                for k_idx in range(3):
                    p = thermo_pings[0].copy()
                    reps.append(ch.process(p))
                    if k_idx == 0:
                        np.testing.assert_array_equal(ch.last["power"], pwr_d353)
                assert ch.cuda_graph_launches == (2 if use_graph else 0)
                fv = ch.fine_power_dlpack()
                assert fv.__dlpack_device__() == (2, 0)
                assert fv.data_ptr() != 0
                for k_idx in range(2):
                    p_deep = thermo_pings[0].copy()
                    geom = p_deep.geometry
                    tx_p, rx_p = geom.tx_pose, geom.rx_pose
                    tx_p.position = (tx_p.position[0], tx_p.position[1], tx_p.position[2] + 5.0)
                    rx_p.position = (rx_p.position[0], rx_p.position[1], rx_p.position[2] + 5.0)
                    geom.tx_pose, geom.rx_pose = tx_p, rx_p
                    p_deep.geometry = geom
                    reps.append(ch.process(p_deep))
                assert ch.cuda_graph_launches == (3 if use_graph else 0)
                reports[(eng, use_graph)] = reps

    for eng in ("cpp", "python"):
        assert reports[(eng, False)][0]["imaging_fallback_pixels"] == rep_d353["imaging_fallback_pixels"]
        assert reports[("cpp", False)][0]["detections"] == rep_d353["detections"]
        for r_eager, r_graph in zip(reports[(eng, False)], reports[(eng, True)]):
            assert r_eager["imaging_fallback_pixels"] == r_graph["imaging_fallback_pixels"]
            assert r_eager["detections"] == r_graph["detections"]
    for r_cpp, r_py in zip(reports[("cpp", True)], reports[("python", True)]):
        assert r_cpp["imaging_fallback_pixels"] == r_py["imaging_fallback_pixels"]
        assert len(r_cpp["detections"]) == len(r_py["detections"])
        for dc, dp in zip(r_cpp["detections"], r_py["detections"]):
            assert dc["range_m"] == pytest.approx(dp["range_m"], abs=1e-4)
            assert dc["bearing_deg"] == pytest.approx(dp["bearing_deg"], abs=1e-4)
            assert dc["snr_db"] == pytest.approx(dp["snr_db"], abs=1e-3)


def _stamp_record_profile(record, profile, water_depth=None):
    rec = record.copy()
    env = rec.environment
    env.profile_depth = [float(v) for v in profile["depth"]]
    env.profile_speed = [float(v) for v in profile["speed"]]
    if water_depth is not None:
        env.water_depth = float(water_depth)
    rec.environment = env
    return rec


def test_mode_scene_python_cpp_parity_across_static_elevation_dynamic_and_disabled():
    """D-362: Python `LiveChain` and C++ `LiveChainCpp` match across every `imaging_profile: {mode: scene}` path:
    (1) explicit `imaging_profile.ssp`, (2) fallback to `elevation.ssp` (inheriting `elevation.water_depth` when
    `imaging_profile.water_depth_m` is unset, and not raising when `elevation.ssp` is absent), (3) dynamic per-ping
    `record.environment.profile_depth`/`profile_speed` with LRU table reuse across steady-state pings and clean 0-ULP
    transition back to uniform-`c` when a subsequent ping carries no cast, and (4) clean no-error disable under
    `beamformer != 'backprojection'` or `doppler.mode == 'sweep_bank'`."""
    from gpusonar.config import load_yaml

    fls_base = dict(load_yaml(DEPLOY / "fls_120k.yaml")["chain"], backend="host", bearings_deg=[-10.0, 40.0, 0.4])
    thermo_pings = _scene("fls_120k_live_thermocline")

    # 1. Explicit imaging_profile.ssp under mode: "scene"
    cfg_explicit = dict(fls_base, imaging_profile={"mode": "scene", "ssp": FLS_PROFILE, "water_depth_m": 60.0})
    cfg_on = dict(fls_base, imaging_profile={"mode": "on", "ssp": FLS_PROFILE, "water_depth_m": 60.0})
    with LiveChain(dict(cfg_on, engine="cpp")) as ch_on:
        rep_on = ch_on.process(thermo_pings[0].copy())
        pwr_on = ch_on.last["power"].copy()
    for eng in ("python", "cpp"):
        with LiveChain(dict(cfg_explicit, engine=eng)) as ch:
            assert ch.imaging_profile is True
            rep = ch.process(thermo_pings[0].copy())
            assert ch.imaging_profile is True and ch.imaging_table_builds == 1
            assert rep["imaging_fallback_pixels"] == rep_on["imaging_fallback_pixels"] > 0
            assert len(rep["detections"]) == len(rep_on["detections"])
            for d_got, d_want in zip(rep["detections"], rep_on["detections"]):
                assert d_got["range_m"] == pytest.approx(d_want["range_m"], abs=0.05)
                assert d_got["bearing_deg"] == pytest.approx(d_want["bearing_deg"], abs=0.05)
                assert d_got["snr_db"] == pytest.approx(d_want["snr_db"], abs=0.05)
            if eng == "cpp":
                np.testing.assert_array_equal(ch.last["power"], pwr_on)

    # 2. Fallback to elevation.ssp (inheriting elevation.water_depth) and no error when elevation.ssp is absent
    long_base = load_yaml(DEPLOY / "flank_vehicle_elevation.yaml")["chain"]
    long_base = {k: v for k, v in long_base.items() if k not in ("sync", "coverage")}
    long_base["backend"] = "host"
    long_no_ssp = dict(long_base, elevation=dict(long_base["elevation"], ssp=None), imaging_profile={"mode": "scene"})
    for eng in ("python", "cpp"):
        with LiveChain(dict(long_no_ssp, engine=eng)) as ch:
            assert ch.imaging_profile is False and ch.imaging_table_builds == 0
    long_el_ssp = dict(long_base, elevation=dict(long_base["elevation"], ssp=LONG_PROFILE, water_depth=200.0),
                       imaging_profile={"mode": "scene"})
    long_ping = _scene("flank_live_thermocline")[0]
    reps_el = {}
    for eng in ("python", "cpp"):
        with LiveChain(dict(long_el_ssp, engine=eng)) as ch:
            assert ch.imaging_profile is True
            reps_el[eng] = ch.process(long_ping.copy())
            assert ch.imaging_profile is True and ch.imaging_table_builds == 3
    assert reps_el["python"]["imaging_fallback_pixels"] == reps_el["cpp"]["imaging_fallback_pixels"]
    assert len(reps_el["python"]["detections"]) == len(reps_el["cpp"]["detections"]) >= 1
    for dp, dc in zip(sorted(reps_el["python"]["detections"], key=lambda d: d["range_m"]),
                      sorted(reps_el["cpp"]["detections"], key=lambda d: d["range_m"])):
        assert dp["range_m"] == pytest.approx(dc["range_m"], abs=0.05)
        assert dp["bearing_deg"] == pytest.approx(dc["bearing_deg"], abs=0.05)

    # 3. Dynamic per-ping record.environment.profile_depth / profile_speed + caching + uniform-c transition
    p0_iso = thermo_pings[0].copy()
    p1_cast = _stamp_record_profile(thermo_pings[0], FLS_PROFILE, water_depth=60.0)
    p2_cast = _stamp_record_profile(thermo_pings[1], FLS_PROFILE, water_depth=60.0)
    p3_iso = thermo_pings[2].copy()
    p4_cast = _stamp_record_profile(thermo_pings[2], FLS_PROFILE, water_depth=60.0)

    off_maps, off_reps = {}, {}
    for eng in ("python", "cpp"):
        with LiveChain(dict(fls_base, engine=eng, imaging_profile={"mode": "off"})) as ch_off:
            off_reps[(eng, 0)] = ch_off.process(p0_iso.copy())
            off_maps[(eng, 0)] = ch_off.last["power"].copy()
        with LiveChain(dict(fls_base, engine=eng, imaging_profile={"mode": "off"})) as ch_off3:
            off_reps[(eng, 3)] = ch_off3.process(p3_iso.copy())
            off_maps[(eng, 3)] = ch_off3.last["power"].copy()

    dyn_reps = {}
    for eng in ("python", "cpp"):
        with LiveChain(dict(fls_base, engine=eng, imaging_profile={"mode": "scene", "record_profile": True})) as ch:
            assert ch.imaging_profile is False and ch.imaging_table_builds == 0
            r0 = ch.process(p0_iso.copy())
            assert ch.imaging_profile is False and ch.imaging_table_builds == 0
            assert "imaging_fallback_pixels" not in r0
            np.testing.assert_array_equal(ch.last["power"], off_maps[(eng, 0)])
            assert r0["detections"] == off_reps[(eng, 0)]["detections"]

            r1 = ch.process(p1_cast.copy())
            assert ch.imaging_profile is True and ch.imaging_table_builds == 1
            assert r1["imaging_fallback_pixels"] == rep_on["imaging_fallback_pixels"]
            if eng == "cpp":
                np.testing.assert_array_equal(ch.last["power"], pwr_on)

            r2 = ch.process(p2_cast.copy())
            assert ch.imaging_profile is True and ch.imaging_table_builds == 1     # cached ImagingProfile + ImagingTable!
            assert r2["imaging_fallback_pixels"] == rep_on["imaging_fallback_pixels"]

            r3 = ch.process(p3_iso.copy())
            assert ch.imaging_profile is False and ch.imaging_table_builds == 1    # clean transition back to uniform-c!
            assert "imaging_fallback_pixels" not in r3
            np.testing.assert_array_equal(ch.last["power"], off_maps[(eng, 3)])

            r4 = ch.process(p4_cast.copy())
            assert ch.imaging_profile is True and ch.imaging_table_builds == 1     # LRU reuse without rebuilding!
            assert r4["imaging_fallback_pixels"] == rep_on["imaging_fallback_pixels"]
            dyn_reps[eng] = [r0, r1, r2, r3, r4]

    for rp, rc in zip(dyn_reps["python"], dyn_reps["cpp"]):
        assert ("imaging_fallback_pixels" in rp) == ("imaging_fallback_pixels" in rc)
        assert rp.get("imaging_fallback_pixels") == rc.get("imaging_fallback_pixels")
        assert len(rp["detections"]) == len(rc["detections"])
        for dp, dc in zip(sorted(rp["detections"], key=lambda d: d["range_m"]),
                          sorted(rc["detections"], key=lambda d: d["range_m"])):
            assert dp["range_m"] == pytest.approx(dc["range_m"], abs=0.05)
            assert dp["bearing_deg"] == pytest.approx(dc["bearing_deg"], abs=0.05)

    # 4. Clean no-error disable under beamformer != "backprojection" or doppler.mode == "sweep_bank"
    small_cast = _stamp_record_profile(_record(), FLS_PROFILE, water_depth=60.0)
    for incompatible in (
        {"beamformer": "farfield", "bearings_deg": [-10.0, 10.0, 2.0]},
        {"beamformer": "backprojection", "cell_statistic": "multiscale", "bearings_deg": [-4.0, 4.0, 2.0],
         "doppler": {"mode": "sweep_bank", "hypotheses": 3}},
    ):
        for ip_cfg in ({"mode": "scene", "record_profile": True}, {"mode": "scene", "ssp": FLS_PROFILE, "water_depth_m": 60.0}):
            maps = {}
            for eng in ("python", "cpp"):
                with LiveChain(dict(fls_base, **incompatible, engine=eng, imaging_profile={"mode": "off"})) as ch_off:
                    rep_want = ch_off.process(small_cast.copy())
                    map_want = ch_off.last["power"].copy()
                with LiveChain(dict(fls_base, **incompatible, engine=eng, imaging_profile=ip_cfg)) as ch_sc:
                    assert ch_sc.imaging_profile is False
                    rep_got = ch_sc.process(small_cast.copy())
                    assert ch_sc.imaging_profile is False and ch_sc.imaging_table_builds == 0
                    assert "imaging_fallback_pixels" not in rep_got
                    np.testing.assert_array_equal(ch_sc.last["power"], map_want)
                    assert rep_got["detections"] == rep_want["detections"]
                    maps[eng] = ch_sc.last["power"].copy()
            np.testing.assert_allclose(maps["python"], maps["cpp"], rtol=1e-4, atol=1e-6)


def test_sonar_live_cli_wires_scenario_profile_in_python_and_cpp(tmp_path):
    """D-362: `tools/sonar_live.py --scenario <scene> --config configs/deploy/fls_120k.yaml` populates
    `chain.imaging_profile.ssp` (and `water_depth_m`) from the scenario's resolved `environment.profile` when
    `mode == 'scene'` has no explicit `ssp`, imaging through the scene's cast identically in `--engine python` and
    `--engine cpp` (and leaving isovelocity scenarios on the one-speed chain)."""
    import importlib.util

    from gpusonar.config import load_scenario_config, load_yaml

    spec = importlib.util.spec_from_file_location("sonar_live_tool", DEPLOY.parents[1] / "tools" / "sonar_live.py")
    sonar_live_tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sonar_live_tool)

    # Check wiring on the shipped catalogue scenario fls_120k_thermocline without running its full reverberation sim
    cfg_cat = load_yaml(DEPLOY / "fls_120k.yaml")
    sonar_live_tool.apply_scenario_profile(cfg_cat, load_scenario_config("fls_120k_thermocline"))
    assert cfg_cat["chain"]["imaging_profile"]["ssp"] == FLS_PROFILE
    assert cfg_cat["chain"]["imaging_profile"]["water_depth_m"] == 60.0

    # End-to-end CLI runs on fls_120k_live_thermocline and its isovelocity twin in both engines
    thermo_scene = str(SCENES / "fls_120k_live_thermocline.yaml")
    iso_scene = str(SCENES / "fls_120k_live_thermocline_iso.yaml")
    deploy_cfg = str(DEPLOY / "fls_120k.yaml")

    # fls_120k_live_thermocline_iso carries a flat profile [1499.443, ...]: hits < 1 ms flat fast path (0 fallbacks)
    iso_out = tmp_path / "iso_py"
    assert sonar_live_tool.main(["--scenario", iso_scene, "--config", deploy_cfg, "--engine", "python",
                                 "--pings", "1", "--out", str(iso_out), "--quiet"]) == 0
    iso_rep = json.loads((iso_out / "report.jsonl").read_text().splitlines()[0])
    assert iso_rep["imaging_fallback_pixels"] == 0
    ref_echo = _first_echo(iso_rep, 15.0)

    # A scenario without environment.profile leaves chain.imaging_profile.ssp unset (uniform-c, no fallback counter)
    import yaml
    no_cast_scene = tmp_path / "no_cast_scene.yaml"
    no_cast_data = load_yaml(iso_scene)
    no_cast_data["environment"].pop("profile", None)
    no_cast_data["fidelity"] = "image_source"
    no_cast_scene.write_text(yaml.safe_dump(no_cast_data))
    no_cast_out = tmp_path / "no_cast_cpp"
    assert sonar_live_tool.main(["--scenario", str(no_cast_scene), "--config", deploy_cfg, "--engine", "cpp",
                                 "--pings", "1", "--out", str(no_cast_out), "--quiet"]) == 0
    no_cast_rep = json.loads((no_cast_out / "report.jsonl").read_text().splitlines()[0])
    assert "imaging_fallback_pixels" not in no_cast_rep

    off_cfg_path = tmp_path / "fls_120k_off.yaml"
    off_cfg = load_yaml(DEPLOY / "fls_120k.yaml")
    off_cfg["chain"]["imaging_profile"] = {"mode": "off"}
    off_cfg_path.write_text(yaml.safe_dump(off_cfg))
    off_out = tmp_path / "thermo_off"
    assert sonar_live_tool.main([str(off_cfg_path), "--scenario", thermo_scene, "--engine", "cpp",
                                 "--pings", "1", "--out", str(off_out), "--quiet"]) == 0
    off_rep = json.loads((off_out / "report.jsonl").read_text().splitlines()[0])
    assert "imaging_fallback_pixels" not in off_rep
    off_echo = _first_echo(off_rep, ref_echo["bearing_deg"])

    scene_reps = {}
    for eng in ("python", "cpp"):
        out_dir = tmp_path / f"thermo_{eng}"
        rc = sonar_live_tool.main(["--scenario", thermo_scene, "--config", deploy_cfg, "--engine", eng,
                                   "--pings", "1", "--out", str(out_dir), "--quiet"])
        assert rc == 0
        scene_reps[eng] = json.loads((out_dir / "report.jsonl").read_text().splitlines()[0])
        assert scene_reps[eng]["imaging_fallback_pixels"] > 0

    assert scene_reps["python"]["imaging_fallback_pixels"] == scene_reps["cpp"]["imaging_fallback_pixels"]
    echo_py = _first_echo(scene_reps["python"], ref_echo["bearing_deg"])
    echo_cpp = _first_echo(scene_reps["cpp"], ref_echo["bearing_deg"])
    assert echo_py["range_m"] == pytest.approx(echo_cpp["range_m"], abs=0.05)
    assert echo_py["bearing_deg"] == pytest.approx(echo_cpp["bearing_deg"], abs=0.05)
    assert abs(echo_py["range_m"] - ref_echo["range_m"]) < abs(off_echo["range_m"] - ref_echo["range_m"]) - 0.2


def test_flat_isovelocity_profile_fast_path_12km_speed_and_parity():
    """Owner requirement (D-362): a flat / isovelocity profile (`speed: [1500.0, 1500.0]`, `max(speed) - min(speed) == 0`)
    bypasses multi-second 12.7 km ray-fan tracing (`< 50 ms` for a 3-row 12.7 km table build, `imaging_fallback_pixels == 0`),
    matches `recon/profile.py` when unanchored, and matches `mode: 'off'` across Python and C++ `LiveChain`."""
    import time

    from gpusonar.sim import make_pose
    from gpusonar.sonar import SonarModel

    sonar = SonarModel.load("flank_long_range_3row", {"receive": {"kind": "baseband", "sample_rate": 4000.0,
                                                                   "window": {"range": [11300.0, 12700.0]}}})
    rec_12k = sonar.make_record(make_pose(position=(0.0, 0.0, 50.0)), environment={"sound_speed": 1500.0})
    bearings = np.radians(np.linspace(-60.0, 60.0, 241))
    dirs = np.column_stack([np.cos(bearings), np.sin(bearings), np.zeros_like(bearings)])
    fine_r = np.linspace(11300.0, 12700.0, 5592).tolist()
    origin = rec_12k.rx_positions().mean(axis=0)

    prof_12k = core.LiveImagingProfile([0.0, 500.0], [1500.0, 1500.0], water_depth=100.0)
    t0 = time.perf_counter()
    tbl = prof_12k.table_for_grid(rec_12k, origin, dirs, fine_r)
    fb = prof_12k.fallbacks_for_grid(rec_12k, origin, dirs, fine_r)
    dt_ms = (time.perf_counter() - t0) * 1e3
    assert dt_ms < 50.0, f"flat 12.7 km table build took {dt_ms:.2f} ms (expected < 50 ms)"
    assert fb == 0 and prof_12k.builds == 1
    assert np.all(tbl["excess"] == 0.0) and np.all(tbl["dsin"] == 0.0)

    # Unanchored flat profile at a shifted speed matches recon/profile.py's straight-ray formula inside ANGLE_GRID's cone
    got_shift = core.live_profile_table([0.0, 200.0], [1512.0, 1512.0], 100.0, [24.0, 24.2], 1500.0, 250.0, 20.0, 30.0)
    want_shift = profile_table({"depth": [0.0, 200.0], "speed": [1512.0, 1512.0], "water_depth": 100.0},
                               [24.0, 24.2], 1500.0, 250.0, (20.0, 30.0))
    finite = np.isfinite(want_shift["excess"])
    assert finite.mean() > 0.98 and np.all(np.isfinite(got_shift["excess"]))
    np.testing.assert_allclose(got_shift["excess"][finite], want_shift["excess"][finite], rtol=0.0, atol=2e-7)
    assert np.all(got_shift["dsin"] == 0.0)

    # Python == C++ LiveChain parity against mode: "off" with flat SSP
    iso_ping = _scene("fls_120k_live_thermocline_iso")[0]
    from gpusonar.config import load_yaml
    base = dict(load_yaml(DEPLOY / "fls_120k.yaml")["chain"], backend="host", bearings_deg=[-10.0, 30.0, 0.4])
    flat_ssp = {"depth": [0.0, 100.0], "speed": [1500.0, 1500.0]}
    for eng in ("python", "cpp"):
        with LiveChain(dict(base, engine=eng, imaging_profile={"mode": "off"})) as ch_off:
            rep_off = ch_off.process(iso_ping.copy())
            pwr_off = ch_off.last["power"].copy()
        with LiveChain(dict(base, engine=eng, imaging_profile={"mode": "scene", "ssp": flat_ssp, "water_depth_m": 60.0})) as ch_flat:
            rep_flat = ch_flat.process(iso_ping.copy())
            pwr_flat = ch_flat.last["power"].copy()
        assert rep_flat["imaging_fallback_pixels"] == 0
        np.testing.assert_allclose(pwr_flat, pwr_off, rtol=1e-6, atol=1e-12)
        assert len(rep_flat["detections"]) == len(rep_off["detections"]) >= 1
        for d_flat, d_off in zip(rep_flat["detections"], rep_off["detections"]):
            assert d_flat["range_m"] == pytest.approx(d_off["range_m"], abs=1e-5)
            assert d_flat["bearing_deg"] == pytest.approx(d_off["bearing_deg"], abs=1e-5)
            assert d_flat["snr_db"] == pytest.approx(d_off["snr_db"], abs=1e-4)


def test_stacked_elevation_and_depth_use_sample_range_under_imaging_profile():
    """D-362: when `imaging_profile` shifts a thermocline echo on the map by >3.8 m relative to its apparent travel-time
    range `0.5 * c_local * tau` (exceeding `elevation`'s +-1.5-cell = +-2.25 m search window), `ImagingProfile.sample_range`
    maps the detection range back into sample coordinates so stacked-row `elevation` finds the echo and produces identical
    valid `elevation_deg`, `depth_m`, and `depth_sigma_m` across Python and C++."""
    from gpusonar.config import load_yaml

    ping = _scene("flank_live_thermocline")[0]
    base = load_yaml(DEPLOY / "flank_vehicle_elevation.yaml")["chain"]
    base = {k: v for k, v in base.items() if k not in ("sync", "coverage")}
    base["backend"] = "host"
    el_cfg = dict(base["elevation"], depth=True, ssp=LONG_PROFILE, water_depth=200.0)
    cfg_on = dict(base, elevation=el_cfg, imaging_profile={"mode": "scene"})
    cfg_off = dict(base, elevation=el_cfg, imaging_profile={"mode": "off"})

    with LiveChain(dict(cfg_off, engine="cpp")) as ch_off:
        rep_off = ch_off.process(ping.copy())
    d_off = _first_echo(rep_off, 30.0)

    reps = {}
    for eng in ("python", "cpp"):
        with LiveChain(dict(cfg_on, engine=eng)) as ch:
            assert ch.imaging_profile is True
            reps[eng] = ch.process(ping.copy())
    for eng in ("python", "cpp"):
        best = _first_echo(reps[eng], 30.0)
        assert best["range_m"] - d_off["range_m"] > 2.25   # +2.39 m shift exceeds elevation's +-2.25 m sample window without sample_range
        assert best.get("elevation_deg") is not None
        assert best.get("depth_m") is not None
        assert best.get("depth_sigma_m") is not None and best["depth_sigma_m"] > 0.0
    bp = _first_echo(reps["python"], 30.0)
    bc = _first_echo(reps["cpp"], 30.0)
    assert bp["range_m"] == pytest.approx(bc["range_m"], abs=1e-3)
    assert bp["elevation_deg"] == pytest.approx(bc["elevation_deg"], abs=1e-3)
    assert bp["depth_m"] == pytest.approx(bc["depth_m"], abs=1e-3)
    assert bp["depth_sigma_m"] == pytest.approx(bc["depth_sigma_m"], rel=1e-3)


def test_gpu_benchmark_suite_if_requested():
    """Opt-in `l4x1` GPU latency & parity benchmark (`GPUSONAR_BENCH_IMGPROFILE=1`); skipped in normal test runs."""
    import os
    import subprocess
    import sys

    if os.environ.get("GPUSONAR_BENCH_IMGPROFILE") != "1":
        pytest.skip("set GPUSONAR_BENCH_IMGPROFILE=1 to run the l4x1 imaging_profile GPU benchmark")
    script = pathlib.Path(__file__).resolve().parents[2] / "tools" / "bench_live_imaging_profile_gpu.py"
    res = subprocess.run([sys.executable, str(script)], text=True)
    assert res.returncode == 0


def test_rolled_array_record_profile_pads_out_of_water_cone_pixels_in_both_engines():
    """sonar-gb8x: on a 2-deg rolled array at 30 m in 100 m water, cone pixels at 2.6 km dip below the seabed (z > 100 m)
    inside broadside. LiveImagingProfile pads out-of-water z rows with one-speed fallback (excess=0, dsin=0) rather than
    returning NaN -> 0.0F, preventing a +2900 dB SO-CFAR cliff at the seabed-crossing bearing and preserving exact C++ ==
    Python parity."""
    import numpy as np
    from gpusonar import _gpusonar as core
    from gpusonar.live import LiveChain
    from gpusonar.sonar import SonarModel

    sonar = SonarModel.load("flank_static_3row_clocks")
    prof = {"depth": [0.0, 15.0, 25.0, 35.0, 100.0], "speed": [1500.0, 1500.0, 1492.5, 1485.0, 1486.1]}
    pose = core.Pose()
    pose.position = (0.0, 0.0, 30.0)
    pose.rpy = (0.0349, 0.0, 0.0)  # 2 deg roll -> cone crosses z = 100 m around |b| = 39.5 deg at 2.6 km
    rec = sonar.make_record(pose, environment={"sound_speed": 1488.75, "water_depth": 100.0, "profile": prof})
    rng = np.random.default_rng(7)
    s = rec.samples
    s.start_time = 3.29135
    n_samp = int(0.41 * s.sample_rate)
    noise = (rng.standard_normal((s.n_channels, n_samp)) + 1j * rng.standard_normal((s.n_channels, n_samp))).astype(np.complex64) * 1e-4
    s.array = noise
    rec.samples = s

    cfg = {"bearings_deg": [-60.0, 60.0, 5.0], "look": "starboard",
           "imaging_profile": {"mode": "scene", "record_profile": True}, "backend": "host"}
    reps = {}
    for engine in ("cpp", "python"):
        with LiveChain(dict(cfg, engine=engine)) as ch:
            reps[engine] = ch.run([rec.copy()])[0]
            if engine == "python":
                assert np.all(ch._last_fine > 0.0), "out-of-water rolled cone pixels were zeroed out"
    for engine in ("cpp", "python"):
        assert reps[engine]["imaging_fallback_pixels"] > 0
        for d in reps[engine]["detections"]:
            assert d["snr_db"] < 100.0, (engine, d)
    assert reps["cpp"]["imaging_fallback_pixels"] == reps["python"]["imaging_fallback_pixels"]
    assert len(reps["cpp"]["detections"]) == len(reps["python"]["detections"])


def test_ray_depth_sound_speed_uses_record_speed_for_travel_time_in_both_engines():
    """sonar-gb8x: ray_depth and ray_depth_arcs take optional sound_speed (the record's speed) so t_want = slant / c_record
    rather than slant / c(receiver) when the two differ; C++ and Python agree."""
    import numpy as np
    from gpusonar import _gpusonar as core, elevation, raytrace

    depth = [0.0, 30.0, 70.0, 1000.0]
    speed = [1500.0, 1500.5, 1494.5, 1510.3]
    prof = raytrace.Profile(depth, speed, 1000.0)
    ers = raytrace.eigenrays(prof, 150.0, 225.0, 6000.0)
    e = ers[0]
    el = -e.arrive  # elevation UP positive (eigenray from 150 -> 225 arrives downward, arrive > 0 -> el = +arrive? check sign)
    c_rec = 1500.0
    slant = c_rec * e.time
    # ray_depth traces from receiver (225) at elevation up = e.arrive (toward 150 m)
    z_cpp = core.ray_depth_arcs(225.0, e.arrive, slant, depth, speed, 1000.0, c_rec)
    z_py_ref = raytrace.ray_depth_reference(225.0, e.arrive, slant, depth, speed, 1000.0, sound_speed=c_rec)
    z_steps_cpp = core.live_ray_depth(225.0, e.arrive, slant, depth, speed, 1000.0, c_rec)
    z_steps_py = elevation.ray_depth(225.0, e.arrive, slant, depth, speed, 1000.0, method="steps", sound_speed=c_rec)
    assert z_cpp == pytest.approx(150.0, abs=0.5)
    assert z_py_ref == pytest.approx(z_cpp, abs=1e-6)
    assert z_steps_cpp == pytest.approx(z_steps_py, abs=1e-8)
    assert z_steps_cpp == pytest.approx(150.0, abs=2.0)
