"""The convolution seabed's whole ping in C++ (`core.SimConvSeabed`, libs/sim/src/conv_seabed.cpp; sonar-lnnh) against
the NumPy reference (sim/fast_seabed.py on the NumPy engine).

The C++ engine runs the cull, the cone-limited shadow test, the preparation, the trains, the per-bin FFTs and the
decimation in one call; the NumPy engine keeps the module's NumPy code. Both follow the same formulas in double
precision, the sums in another order, and both round the result to the record's float32, so they agree to a float32
rounding, not to the bit. Bound (ours, the brief's): every sample within 1e-6 of the record's peak (a float32 rounding
is 6e-8 of a value; measured 2.3e-16 to 2.8e-16 of the peak on these cases, 3.5e-9 on a 385,601-sample real
HFM record where one float32 rounding fell the other way; printed), the same points kept and the same pairs counted. Cases: the sparse bed of test_fast_seabed.py (baseband, two pings, the platform moving), a denser bed with a
sphere, a box and a capsule occluder and the beam floor, a real passband record, and an HFM and a CW pulse.
"""

import copy

import numpy as np
import pytest

from gpusonar import _gpusonar as core
from gpusonar.config import load_scenario_config
from gpusonar.sim import engine as sim_engine
from gpusonar.sim import fast_seabed, simulator
from gpusonar.sim.scene import build_scene

pytestmark = pytest.mark.skipif(not hasattr(core, "SimConvSeabed"), reason="module without the C++ convolution seabed")
BOUND = 1e-6


def _cfg(density=2.0, pings=2, x_range=(0.0, 4.0), sonar=None):
    cfg = copy.deepcopy(load_scenario_config("sas_minsas_speckle", None, expand=False))
    cfg["platform"]["legs"] = [{"start": [2.0, 0.0, 28.0], "heading_deg": 0.0, "pings": pings}]
    cfg["scene"] = [{"type": "seafloor", "label": "seabed", "x_range": list(x_range), "y_range": [47.0, 53.0],
                     "depth": 40.0, "density": density, "lambert_mu_db": -27.0, "synthesis": "convolution"}]
    cfg["receiver"] = {"adc": False}
    if sonar:
        cfg["sonar_overrides"] = sonar
    return cfg


def _both(cfg, occluders=(), beam_floor_db=None):
    """[(numpy, cpp, stats numpy, stats cpp)] per ping of the scene's convolution bed."""
    scene = build_scene(copy.deepcopy(cfg["scene"]), np.random.default_rng(0))
    scene.occluders.extend(occluders)
    records = simulator.run_scenario(copy.deepcopy(cfg), engine="numpy").records
    out = []
    for rec in records:
        kw = dict(tx_position=np.array(rec.tx_position()), rx_reference=rec.rx_positions().mean(axis=0),
                  absorption=(300.0e+3, 360.0e+3, list(np.linspace(0.07, 0.11, 16))), beam_floor_db=beam_floor_db)
        prov = simulator.make_provider("free_field", 1500.0)
        sn, sc = {}, {}
        a = fast_seabed.add_fast_beds(rec, scene, prov, stats=sn, engine="numpy", **kw)
        b = fast_seabed.add_fast_beds(rec, scene, prov, stats=sc, engine="cpp", backend=core.Backend.Host, **kw)
        out.append((a, b, sn, sc))
    return out


def _check(pairs, label):
    worst = 0.0
    for a, b, sn, sc in pairs:
        assert sn == sc, (sn, sc)
        assert a is not None and b is not None and a.dtype == b.dtype and a.shape == b.shape
        peak = float(np.max(np.abs(a)))
        assert peak > 0.0
        worst = max(worst, float(np.max(np.abs(a.astype(complex) - b.astype(complex)))) / peak)
    print(f"CONVCPP {label}: max |cpp - numpy| / peak = {worst:.3g} (bound {BOUND:g})")
    assert worst <= BOUND


def test_the_cpp_ping_is_the_numpy_ping_on_the_sparse_bed():
    _check(_both(_cfg(2.0)), "sparse, baseband, 2 pings")


def test_the_cpp_ping_is_the_numpy_ping_with_occluders_and_the_beam_floor():
    occ = [("sphere", np.array([2.0, 49.0, 39.5]), 0.5), ("box", np.array([0.5, 50.0, 39.2]), np.array([1.5, 50.6, 40.0])),
           ("capsule", (np.array([2.5, 51.0, 39.8]), np.array([3.5, 52.0, 39.8])), 0.15)]
    pairs = _both(_cfg(200.0, pings=1, x_range=(-6.0, 10.0)), occluders=occ, beam_floor_db=-30.0)
    # The occluders and the floor did cull: fewer kept points than the bed has.
    assert all(sc["kept"] < sc["points"] for _, _, _, sc in pairs)
    _check(pairs, "dense, occluders, beam floor")


def test_the_cpp_ping_is_the_numpy_ping_on_a_real_passband_record():
    sonar = {"receive": {"kind": "real", "sample_rate": 1.5e+6, "window": {"range": [47.0, 53.0]}}}
    _check(_both(_cfg(2.0, pings=1, sonar=sonar)), "real passband")


@pytest.mark.parametrize("wave", ["hfm", "cw"])
def test_the_cpp_ping_is_the_numpy_ping_for_other_pulses(wave):
    tx = {"type": wave, "f_start": 320.0e+3, "f_stop": 340.0e+3 if wave == "hfm" else 320.0e+3, "duration": 2.0e-3,
          "window_alpha": 0.1}
    sonar = {"receive": {"kind": "baseband", "sample_rate": 60.0e+3, "window": {"range": [44.0, 60.0]}}, "transmit": {"waveform": tx}}
    _check(_both(_cfg(2.0, pings=1, sonar=sonar)), wave)


def test_the_cpp_engine_runs_the_whole_ping_in_cpp_and_says_so():
    cfg = _cfg(2.0, pings=1)
    calls = []
    orig = fast_seabed.trains_numpy
    fast_seabed.trains_numpy = lambda *a, **k: calls.append(1) or orig(*a, **k)
    try:
        rec = simulator.run_scenario(copy.deepcopy(cfg), engine="cpp").records[0]
    finally:
        fast_seabed.trains_numpy = orig
    assert not calls
    import json
    note = json.loads(rec.metadata.extra_json)["gpusonar"]["engine"]
    assert "cpp_host" in note["synthesis"]
    assert sim_engine.resolve("cpp") == "cpp"


def test_the_host_switch_and_the_backend_choice():
    assert fast_seabed.conv_backend(None) == core.Backend.Host
    assert fast_seabed.conv_backend(core.Backend.Cuda) == core.Backend.Cuda
    import os
    old = os.environ.get("GPUSONAR_CONVBED_BACKEND")
    os.environ["GPUSONAR_CONVBED_BACKEND"] = "host"
    try:
        assert fast_seabed.conv_backend(core.Backend.Cuda) == core.Backend.Host
    finally:
        if old is None:
            del os.environ["GPUSONAR_CONVBED_BACKEND"]
        else:
            os.environ["GPUSONAR_CONVBED_BACKEND"] = old


FLOAT_BOUND = 1e-4


def test_the_metal_kernel_s_single_precision_pairs_on_the_host():
    # The Metal path's pairs in float with relative delays (libs/sim/include/sonar/sim/conv_seabed_float.hpp, the
    # arithmetic of conv_seabed_metal.metal, still with the sonar-43ov ramp: ramp_order 0 on both sides) against the
    # double host path, run on the host: the record within
    # FLOAT_BOUND of its peak (ours: float rounding of the weights and of the small delay differences; printed).
    occ = [("sphere", np.array([2.0, 49.0, 39.5]), 0.5)]
    cfg = _cfg(200.0, pings=2, x_range=(-6.0, 10.0))
    scene = build_scene(copy.deepcopy(cfg["scene"]), np.random.default_rng(0))
    scene.occluders.extend(occ)
    records = simulator.run_scenario(copy.deepcopy(cfg), engine="numpy").records
    orig = fast_seabed.cpp_scalars
    worst = 0.0
    for rec in records:
        kw = dict(tx_position=np.array(rec.tx_position()), rx_reference=rec.rx_positions().mean(axis=0),
                  absorption=(300.0e+3, 360.0e+3, list(np.linspace(0.07, 0.11, 16))), beam_floor_db=-30.0,
                  engine="cpp", backend=core.Backend.Host)
        prov = simulator.make_provider("free_field", 1500.0)
        sd, sf = {}, {}

        def legacy(*args, **kwargs):
            sc, e, p = orig(*args, **kwargs)
            sc["ramp_order"] = 0
            return sc, e, p
        fast_seabed.cpp_scalars = legacy
        try:
            a = fast_seabed.add_fast_beds(rec, scene, prov, stats=sd, **kw)
        finally:
            fast_seabed.cpp_scalars = orig

        def with_float(*args, **kwargs):
            sc, e, p = orig(*args, **kwargs)
            sc["float_pairs"] = 1
            sc["ramp_order"] = 0          # the Metal arithmetic has the sonar-43ov ramp until it is ported
            return sc, e, p
        fast_seabed.cpp_scalars = with_float
        try:
            b = fast_seabed.add_fast_beds(rec, scene, prov, stats=sf, **kw)
        finally:
            fast_seabed.cpp_scalars = orig
        assert sd["kept"] == sf["kept"] and abs(sd["pairs"] - sf["pairs"]) <= 1e-4 * sd["pairs"]
        peak = float(np.max(np.abs(a)))
        worst = max(worst, float(np.max(np.abs(a - b))) / peak)
    print(f"CONVCPP float pairs (Metal arithmetic): max |float - double| / peak = {worst:.3g} (bound {FLOAT_BOUND:g})")
    assert worst <= FLOAT_BOUND


def test_the_float_structs_are_the_metal_structs_field_for_field():
    # conv_seabed_float.hpp's ConvFloat* (compiled and tested here) against conv_seabed_metal.mm's and .metal's Metal*
    # (test_metal_backend.py holds the .mm against the .metal).
    from pathlib import Path
    from test_metal_backend import _parse_all_structs
    root = Path(__file__).resolve().parents[2]
    host = _parse_all_structs((root / "libs/sim/include/sonar/sim/conv_seabed_float.hpp").read_text(encoding="utf-8"))
    mm = _parse_all_structs((root / "libs/sim/src/conv_seabed_metal.mm").read_text(encoding="utf-8"))
    for name in ("Params", "Element", "Point"):
        assert host["ConvFloat" + name] == mm["MetalConv" + name], name


def test_the_cpp_ping_is_the_numpy_ping_behind_a_mesh_occluder():
    # A mesh (the manta mine of sas_minsas_mesh_shipwreck) shadows the bed: the C++ engine tests it in Python on the
    # points above the beam floor (core.SimConvSeabed.floor_candidates) and passes the result as a mask.
    cfg = _cfg(200.0, pings=1, x_range=(-6.0, 10.0))
    cfg["scene"].append({"type": "mesh", "label": "mine", "shape": "manta_mine", "origin": [2.0, 49.0, 40.0],
                         "radius_bottom_m": 0.50, "radius_top_m": 0.32, "height_m": 0.48, "n_azimuth": 28,
                         "reflection": 0.85, "max_edge_m": 0.18, "cast_shadow": True})
    scene = build_scene(copy.deepcopy(cfg["scene"]), np.random.default_rng(0))
    assert any(o[0] == "mesh" for o in scene.occluders)
    # sonar-lnnh: on the C++ engine the mesh is tested in C++ (conv_seabed_mesh_hidden), not by fast_seabed._visible.
    calls = []
    orig = fast_seabed._visible

    def counted(scene_, sensor, pts):
        calls.append(len(pts))
        return orig(scene_, sensor, pts)
    fast_seabed._visible = counted
    try:
        pairs = _both(cfg, beam_floor_db=-30.0)
    finally:
        fast_seabed._visible = orig
    assert calls, "the NumPy engine tests the mesh in Python"
    n_numpy = len(calls)
    calls.clear()
    fast_seabed._visible = counted
    try:
        _both(cfg, beam_floor_db=-30.0)
    finally:
        fast_seabed._visible = orig
    assert len(calls) == n_numpy          # only the NumPy engine's calls: the C++ engine made none
    _check(pairs, "mesh occluder")
