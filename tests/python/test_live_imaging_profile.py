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
    got = live.imaging_profile_choice(dict(base, imaging_profile={"ssp": ssp}))
    assert got == {"depth": [0.0, 100.0], "speed": [1500.0, 1490.0], "water_depth": None, "surface_z": 0.0,
                   "anchor_local": True, "anchor_decay_m": 0.0}
    el = dict(base, elevation={"ssp": ssp, "surface_z": 1.5})
    assert live.imaging_profile_choice(el) is None                                            # auto: elevation.ssp alone, off
    assert live.imaging_profile_choice(dict(el, imaging_profile={"mode": "on"}))["surface_z"] == 1.5   # on: elevation.ssp
    assert live.imaging_profile_choice(dict(el, imaging_profile={"mode": "off"})) is None     # the chain before D-353
    assert live.imaging_profile_choice(dict(el, beamformer="farfield", imaging_profile={"ssp": ssp})) is None   # auto: cannot act
    for bad, match in ((dict(base, imaging_profile={"mode": "on"}), "no profile"),
                       (dict(el, beamformer="farfield", imaging_profile={"mode": "on"}), "backprojection"),
                       (dict(base, imaging_profile={"mode": "maybe"}), "auto, on or off"),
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
    for cfg in ({}, {"elevation": {"ssp": ssp}}, {"elevation": {"ssp": ssp}, "imaging_profile": {"mode": "off"}},
                {"elevation": {"ssp": ssp}, "imaging_profile": {"mode": "on"}}, {"imaging_profile": {"ssp": ssp}},
                {"imaging_profile": {"ssp": ssp}, "doppler": {"mode": "sweep_bank"}}):
        want = live.imaging_profile_choice(live._merge(live.DEFAULTS, cfg)) is not None
        assert core.LiveChainCpp(live.cpp_chain_options(cfg)).imaging_profile == want, cfg


DEPLOY = pathlib.Path(__file__).resolve().parents[2] / "configs" / "deploy"


def test_no_shipped_deployment_file_images_through_a_profile_by_default():
    """The orchestrator's ruling for D-353: no shipped file's result moves. The seven that carry a profile
    (elevation.ssp, the face builds) resolve to the one-speed map in both engines, through the binding and through the
    program's key=value text; every other shipped file too. The bit-for-bit report lines are in test_live_cpp.py."""
    from gpusonar.config import load_yaml
    with_profile = []
    for path in sorted(DEPLOY.glob("*.yaml")):
        chain = load_yaml(path).get("chain") or {}
        if ((chain.get("elevation") or {}).get("ssp")):
            with_profile.append(path.stem)
        merged = live._merge(live.DEFAULTS, chain)
        assert live.imaging_profile_choice(merged) is None, path.stem
        o = live.cpp_chain_options(chain, live.sync_reference(chain))
        assert not any(k.startswith("imaging_profile") for k in o), path.stem
        text = json.loads(core.live_options_from_text("".join(f"{k}={v}\n" for k, v in live.program_options(chain).items())))
        assert "imaging_profile" not in text, path.stem
        o.pop("sync", None)
        assert core.LiveChainCpp(o).imaging_profile is False, path.stem
    assert with_profile == ["popoto_vehicle_3x40", "popoto_vehicle_3x40_2ring", "popoto_vehicle_3x40_4ring", "popoto_vehicle_3x40_8k",
                            "popoto_vehicle_3x40_ss5", "popoto_vehicle_elevation", "popoto_vehicle_elevation_ss5"]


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
    """popoto_live_thermocline against its twin: the three-row face at 60 m in a -0.5 /s gradient, a point at its own
    depth 800 m out at 30 degrees, through the shipped face file's chain (configs/deploy/popoto_vehicle_elevation.yaml)
    without the board synchronisation (the pings are simulated synchronous), the coverage picture and the elevation
    stage (which reports a range of its own, so the map's range would not show; D-353 states that interaction), the
    profile given as imaging_profile.ssp. Measured (ours): range error against the twin -3.94 m one-speed, -0.02 m
    through the profile; bearing -0.62 deg against +0.16 deg."""
    from gpusonar.config import load_yaml
    chain = load_yaml(pathlib.Path(__file__).resolve().parents[2] / "configs" / "deploy" / "popoto_vehicle_elevation.yaml")["chain"]
    chain = {k: v for k, v in chain.items() if k not in ("sync", "coverage", "elevation")}
    chain["backend"] = "host"
    ip = {"ssp": LONG_PROFILE, "water_depth_m": 200.0}
    twin = _run(dict(chain, imaging_profile=dict(ip, mode="off")), _scene("popoto_live_thermocline_iso"))
    thermo = _scene("popoto_live_thermocline")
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
    """Through the chain (Python engine; test_live_cpp.py holds the C++ one equal): popoto_live_thermocline imaged
    through its profile made 12 m/s too fast everywhere lands where the true profile puts it when anchored (the default)
    and 6.4 m long when not (measured: 806.42 against 800.01 m; the twin 800.00 m); and the FLS scene's window beyond
    the 183 m shadow boundary keeps a map (before: the kernel dropped those points, the map was 0 there), its points
    counted on the report line."""
    from gpusonar.config import load_yaml
    chain = load_yaml(DEPLOY / "popoto_vehicle_elevation.yaml")["chain"]
    chain = {k: v for k, v in chain.items() if k not in ("sync", "coverage", "elevation")}
    chain["backend"] = "host"
    fast = {"depth": LONG_PROFILE["depth"], "speed": [v + 12.0 for v in LONG_PROFILE["speed"]]}
    thermo = _scene("popoto_live_thermocline")
    twin = _first_echo(_run(chain, _scene("popoto_live_thermocline_iso"))[0], 29.5, 2.0)["range_m"]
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
    chain = load_yaml(DEPLOY / "popoto_vehicle_elevation.yaml")["chain"]
    chain = {k: v for k, v in chain.items() if k not in ("sync", "coverage")}
    chain["backend"] = "host"
    chain["elevation"] = dict(chain["elevation"], ssp=LONG_PROFILE)
    twin = _first_echo(_run(dict(chain, imaging_profile={"mode": "off"}), _scene("popoto_live_thermocline_iso"))[0], 29.5, 2.0)
    thermo = _scene("popoto_live_thermocline")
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
    base_cfg = load_yaml(DEPLOY / "popoto_vehicle_elevation.yaml")["chain"]
    base_cfg = {k: v for k, v in base_cfg.items() if k not in ("sync", "coverage")}
    base_cfg["elevation"] = dict(base_cfg["elevation"], ssp=LONG_PROFILE)
    base_cfg["imaging_profile"] = {"mode": "on", "water_depth_m": 200.0}
    thermo_pings = _scene("popoto_live_thermocline")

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



