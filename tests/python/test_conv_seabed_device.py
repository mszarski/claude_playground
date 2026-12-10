"""The convolution seabed's ping on CUDA against the host C++ path (sonar-lnnh; runs in the GPU job).

libs/sim/src/conv_seabed_cuda.cu runs the cull, the shadows, the preparation, the trains, the FFTs and the decimation on
the device with the bed uploaded once (core.SimConvSeabed keeps it); the host path is libs/sim/src/conv_seabed.cpp,
held to the NumPy reference by test_conv_seabed_cpp.py. The same formulas in double precision; the device's trains
are fixed-point integer sums (exact and order-free), so two CUDA runs give the same record to the bit (asserted), and
the device differs from the host only by its own sin/cos/exp, contracted multiply-adds and cuFFT against pocketfft.
Bound (the brief's): every sample within 1e-5 of the record's peak; the kept points and pairs within 1e-6 of their
count (a grazing shadow line or a point at the beam floor may fall the other way within rounding); measured values are
printed. Cases: a small bed with sphere, box and capsule occluders and the beam floor; the `sas_minsas_speckle` bed
(390 k points), one ping; the `sas_minsas_survey` bed (6.2 M points) with GPUSONAR_CONVGPU_SURVEY=1 (its host ping is
tens of seconds). The wall time of each path is printed (first CUDA ping includes the upload).
"""

import copy
import os
import time

import numpy as np
import pytest

from gpusonar import _gpusonar as core
from gpusonar.config import load_scenario_config
from gpusonar.sim import fast_seabed, simulator
from gpusonar.sim.scene import build_scene

pytestmark = pytest.mark.skipif(not (hasattr(core, "SimConvSeabed") and core.cuda_available()), reason="no CUDA device")
BOUND = 1e-5


def _scene_cfg(name):
    cfg = copy.deepcopy(load_scenario_config(name, None, expand=False))
    leg = dict(cfg["platform"]["legs"][0], pings=2)
    cfg["platform"]["legs"] = [leg]
    beds = [it for it in cfg["scene"] if it.get("type") == "seafloor"]
    for it in beds:
        it["synthesis"] = "convolution"
    cfg["receiver"] = {"adc": False}
    return cfg


def _small_cfg():
    cfg = copy.deepcopy(load_scenario_config("sas_minsas_speckle", None, expand=False))
    cfg["platform"]["legs"] = [{"start": [2.0, 0.0, 28.0], "heading_deg": 0.0, "pings": 2}]
    cfg["scene"] = [{"type": "seafloor", "label": "seabed", "x_range": [-6.0, 10.0], "y_range": [47.0, 53.0],
                     "depth": 40.0, "density": 200.0, "lambert_mu_db": -27.0, "synthesis": "convolution"}]
    cfg["receiver"] = {"adc": False}
    return cfg


def _compare(cfg, label, occluders=(), beam_floor_db="scene"):
    scene = build_scene(copy.deepcopy(cfg["scene"]), np.random.default_rng(int(cfg.get("seed", 0))))
    scene.occluders.extend(occluders)
    floor = (cfg.get("synthesis") or {}).get("beam_floor_db") if beam_floor_db == "scene" else beam_floor_db
    cfg_run = copy.deepcopy(cfg)
    cfg_run["scene"] = [{"type": "seafloor", "label": "tiny", "x_range": [0.0, 0.1], "y_range": [50.0, 50.1], "depth": 40.0,
                         "density": 100.0, "lambert_mu_db": -27.0}]            # records only (their geometry)
    records = simulator.run_scenario(cfg_run, engine="cpp").records
    prov = simulator.make_provider("free_field", 1500.0)
    worst = 0.0
    for rec in records:
        kw = dict(tx_position=np.array(rec.tx_position()), rx_reference=rec.rx_positions().mean(axis=0),
                  absorption=(300.0e+3, 360.0e+3, list(np.linspace(0.07, 0.11, 16))), beam_floor_db=floor, engine="cpp")
        sh, sd, sd2 = {}, {}, {}
        t0 = time.perf_counter()
        host = fast_seabed.add_fast_beds(rec, scene, prov, stats=sh, backend=core.Backend.Host, **kw)
        t1 = time.perf_counter()
        dev = fast_seabed.add_fast_beds(rec, scene, prov, stats=sd, backend=core.Backend.Cuda, **kw)
        t2 = time.perf_counter()
        dev2 = fast_seabed.add_fast_beds(rec, scene, prov, stats=sd2, backend=core.Backend.Cuda, **kw)
        t3 = time.perf_counter()
        print(f"CONVGPU {label}: host {t1 - t0:.3f} s, cuda {t2 - t1:.3f} s then {t3 - t2:.3f} s; stats host {sh} cuda {sd}")
        assert host is not None and dev is not None and host.shape == dev.shape and host.dtype == dev.dtype
        assert np.array_equal(dev, dev2), "two CUDA runs differ"
        for k in ("kept", "pairs"):
            assert abs(sh[k] - sd[k]) <= 1e-6 * max(sh[k], 1) + 0.5, (k, sh[k], sd[k])
        peak = float(np.max(np.abs(host)))
        assert peak > 0.0
        worst = max(worst, float(np.max(np.abs(host.astype(complex) - dev.astype(complex)))) / peak)
    print(f"CONVGPU {label}: max |cuda - host| / peak = {worst:.3g} (bound {BOUND:g})")
    assert worst <= BOUND


def test_cuda_ping_matches_the_host_with_occluders_and_the_beam_floor():
    occ = [("sphere", np.array([2.0, 49.0, 39.5]), 0.5), ("box", np.array([0.5, 50.0, 39.2]), np.array([1.5, 50.6, 40.0])),
           ("capsule", (np.array([2.5, 51.0, 39.8]), np.array([3.5, 52.0, 39.8])), 0.15)]
    _compare(_small_cfg(), "small bed, occluders, floor", occluders=occ, beam_floor_db=-30.0)


SCENES = ["sas_minsas_speckle"] + (["sas_minsas_survey"] if os.environ.get("GPUSONAR_CONVGPU_SURVEY") else [])


@pytest.mark.parametrize("name", SCENES)
def test_cuda_ping_matches_the_host_on_a_shipped_bed(name):
    _compare(_scene_cfg(name), name)


def test_cuda_static_scatterers_match_the_host():
    # Opt-in `synthesis.static_scatterers: convolution` (sonar-lnnh): kept paths in raw mode, host against CUDA.
    cfg = _small_cfg()
    rec = simulator.run_scenario(copy.deepcopy(cfg), engine="cpp").records[0]
    rng = np.random.default_rng(1)
    q = np.column_stack([rng.uniform(-4.0, 8.0, 20000), rng.uniform(47.5, 52.5, 20000), np.full(20000, 39.8)])
    amp = (rng.standard_normal(20000) + 1j * rng.standard_normal(20000)) * 1e-2
    kw = dict(absorption=(300.0e+3, 360.0e+3, list(np.linspace(0.07, 0.11, 16))), spreading=True, engine="cpp")
    host = fast_seabed.add_static_paths(rec, q, amp, backend=core.Backend.Host, **kw)
    dev = fast_seabed.add_static_paths(rec, q, amp, backend=core.Backend.Cuda, **kw)
    worst = float(np.max(np.abs(host.astype(complex) - dev.astype(complex)))) / float(np.max(np.abs(host)))
    print(f"CONVGPU static scatterers: max |cuda - host| / peak = {worst:.3g} (bound {BOUND:g})")
    assert worst <= BOUND
