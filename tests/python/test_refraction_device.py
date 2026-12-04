"""sonar-xp9i phase 2 on a CUDA device (runs in the GPU job; skips without a device).

1. Synthesis: phase 1 said the CUDA synthesis kernel needs nothing new for the `refracted` tier, because the provider
   hands it apparent positions as Bellhop's provider does. Held here: the refracted scenes' records synthesised on the
   CUDA backend against the host backend, within the tolerance the suite holds host and CUDA synthesis to for the
   other tiers (tests/python/test_sim.py: 1e-4 of the peak; float32 accumulation in a different order).
2. Imaging: the backprojection kernel's profile correction (BpProfileTable) on CUDA against the host, on the FLS and
   SAS thermocline scenes, within 1e-4 of the peak (the same kernel body; float32 sums in a different order).
"""

import copy
import warnings

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import recon
from gpusonar.config import load_scenario_config
from gpusonar.sim.simulator import run_scenario

core = gs.core
pytestmark = pytest.mark.skipif(not core.cuda_available(), reason="no CUDA device")
TOL = 1e-4


def _cfg(name, pings=1, points_only=False):
    cfg = copy.deepcopy(load_scenario_config(name, None, expand=False))
    cfg["pings"] = dict(cfg["pings"], count=pings)
    if points_only:
        keep = []
        for item in cfg["scene"]:
            if item["type"] == "sphere":
                keep.append({"type": "points", "label": item["label"], "positions": [item["centre"]], "target_strength_db": 0.0})
            elif item["type"] == "points":
                keep.append(item)
        cfg["scene"] = keep
        cfg["reverberation"] = []
    return cfg


def _run(cfg, backend):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_scenario(cfg, backend=backend)


@pytest.mark.parametrize("name", ["fls_120k_thermocline", "fls_120k_thermocline_mesh", "sas_auv_thermocline"])
def test_refracted_synthesis_host_equals_cuda(name):
    cfg = _cfg(name, pings=1)
    a = _run(cfg, core.Backend.Host).records
    b = _run(cfg, core.Backend.Cuda).records
    for ra, rb in zip(a, b):
        x, y = np.asarray(ra.samples.array), np.asarray(rb.samples.array)
        assert np.max(np.abs(x)) > 0.0
        print(f"{name}: host against CUDA synthesis {np.max(np.abs(x - y)) / np.max(np.abs(x)):.2e} of the peak")
        assert np.max(np.abs(x - y)) < TOL * np.max(np.abs(x)), np.max(np.abs(x - y)) / np.max(np.abs(x))
    assert '"synthesis": "cpp_cuda"' in b[0].metadata.extra_json


def test_profile_correction_host_equals_cuda_fls():
    rec = _run(_cfg("fls_120k_thermocline", points_only=True), core.Backend.Host).records
    env = load_scenario_config("fls_120k_thermocline", None, expand=False)["environment"]
    prof = {"depth_m": env["profile"]["depth_m"], "speed_m_s": env["profile"]["speed_m_s"], "water_depth_m": 60.0}
    ranges, bearings = np.arange(190.0, 215.0, 0.05), np.radians(np.arange(-10.0, 0.0, 0.1))
    kw = dict(interp="sinc", window="hann", sound_speed_profile=prof, image_depth=45.0)
    a = recon.fan_image(rec, ranges, bearings, backend=core.Backend.Host, **kw).image
    b = recon.fan_image(rec, ranges, bearings, backend=core.Backend.Cuda, **kw).image
    print(f"FLS profile correction, host against CUDA: {np.max(np.abs(a - b)) / np.max(np.abs(a)):.2e} of the peak")
    assert np.max(np.abs(a - b)) < TOL * np.max(np.abs(a)), np.max(np.abs(a - b)) / np.max(np.abs(a))


def test_profile_correction_host_equals_cuda_sas_with_culling():
    rec = _run(_cfg("sas_auv_thermocline", pings=30, points_only=True), core.Backend.Host).records
    recon.prepare(rec, backend=core.Backend.Host)
    env = load_scenario_config("sas_auv_thermocline", None, expand=False)["environment"]
    prof = {"depth_m": env["profile"]["depth_m"], "speed_m_s": env["profile"]["speed_m_s"], "water_depth_m": 25.0}
    x, y = np.arange(4.0, 12.0, 0.01), np.arange(36.0, 40.0, 0.01)
    X, Y = np.meshgrid(x, y, indexing="ij")
    pts = np.stack([X, Y, np.full_like(X, 24.0)], axis=-1)
    a = recon.sas_image(rec, pts, sound_speed_profile=prof, backend=core.Backend.Host)
    b = recon.sas_image(rec, pts, sound_speed_profile=prof, backend=core.Backend.Cuda)
    print(f"SAS profile correction, host against CUDA: {np.max(np.abs(a - b)) / np.max(np.abs(a)):.2e} of the peak")
    assert np.max(np.abs(a - b)) < TOL * np.max(np.abs(a)), np.max(np.abs(a - b)) / np.max(np.abs(a))


def test_profile_correction_refuses_cuda_graph():
    rec = _run(_cfg("fls_120k_thermocline_iso", points_only=True), core.Backend.Host).records
    recon.prepare(rec, backend=core.Backend.Host)
    pts = np.array([[150.0, 0.0, 24.0]])
    tab = recon.profile.table_for(rec, pts, {"depth": [0.0, 60.0], "speed": [1499.443, 1499.443], "water_depth": 60.0})
    with pytest.raises(ValueError, match="cuda_graph"):
        core.backproject(rec, pts, refraction=tab, backend=core.Backend.Cuda, cuda_graph=True)
