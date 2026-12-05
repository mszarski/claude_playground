"""The live chain's map through a depth-only sound-speed profile (D-353, sonar-87rm).

The offline imaging path images through a profile since D-332 (recon/profile.py, the kernel's BpProfileTable). The live
chain now does too, in both engines, with tables from one C++ builder (libs/live imaging_profile.hpp, the port of
recon/profile.py `profile_table` on libs/sim's refracted first-arrival solver; core.LiveImagingProfile). Here: the port
against the Python function, the chain's sizing and cache, the option's resolution, and that the option acts and helps
on a thermocline scene for a forward-looking line array and for the long-range face (the scenes are test data under
tests/python/data/scenes, each with an isovelocity twin). The two engines' equality is in test_live_cpp.py.
"""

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
    assert got == {"depth": [0.0, 100.0], "speed": [1500.0, 1490.0], "water_depth": None, "surface_z": 0.0}
    el = dict(base, elevation={"ssp": ssp, "surface_z": 1.5})
    assert live.imaging_profile_choice(el)["surface_z"] == 1.5                                # elevation.ssp, auto
    assert live.imaging_profile_choice(dict(el, imaging_profile={"mode": "off"})) is None     # the chain before D-353
    assert live.imaging_profile_choice(dict(el, beamformer="farfield")) is None               # auto: cannot act, off
    for bad, match in ((dict(base, imaging_profile={"mode": "on"}), "no profile"),
                       (dict(el, beamformer="farfield", imaging_profile={"mode": "on"}), "backprojection"),
                       (dict(base, imaging_profile={"mode": "maybe"}), "auto, on or off"),
                       (dict(base, imaging_profile={"ssp": ssp, "water_depth_m": -1.0}), "water_depth_m")):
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
                {"imaging_profile": {"ssp": ssp}}, {"elevation": {"ssp": ssp}, "doppler": {"mode": "sweep_bank"}}):
        want = live.imaging_profile_choice(live._merge(live.DEFAULTS, cfg)) is not None
        assert core.LiveChainCpp(live.cpp_chain_options(cfg)).imaging_profile == want, cfg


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
