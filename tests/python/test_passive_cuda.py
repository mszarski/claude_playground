"""The one-way passive sources' per-sample sums on CUDA (sonar-7n1z) against the host kernels (runs in the GPU job).

libs/sim/src/passive_cuda.cu repeats the per-sample loops of passive_stream.cpp (tones, and noise / ship signature /
file series through the windowed-sinc interpolation) one device thread a (channel, sample), in double precision, from
knot tables and shaped series the host builds. The device forms each sample's sum over rays before adding it to the
record, and its sin/cos round differently, so it is the host to rounding, not to the bit. Stated tolerance (ours): the
float32 record of a shipped passive scene within 1e-6 of its peak (the bound the suite holds host and CUDA echo
synthesis to on small scenes is 1e-5 of the peak; the double-precision sums here leave only the float32 storage).
Selection: a CUDA ping runs the device kernels by default; GPUSONAR_PASSIVE_BACKEND=host keeps the host ones.
"""

import copy

import numpy as np
import pytest

import gpusonar as gs
from gpusonar.config import load_scenario_config
from gpusonar.sim.simulator import run_scenario

core = gs.core
cuda = pytest.mark.skipif(not core.cuda_available(), reason="no CUDA device")


def _record(scene, monkeypatch, host_kernels):
    if host_kernels:
        monkeypatch.setenv("GPUSONAR_PASSIVE_BACKEND", "host")
    else:
        monkeypatch.delenv("GPUSONAR_PASSIVE_BACKEND", raising=False)
    cfg = copy.deepcopy(load_scenario_config(scene, expand=False))
    cfg["pings"] = dict(cfg.get("pings") or {}, count=1)
    return np.asarray(run_scenario(cfg, backend=core.Backend.Cuda).records[0].samples.array)


@cuda
@pytest.mark.parametrize("scene", ["flank_passive_moving_ships"])
def test_passive_sources_on_cuda_give_the_host_kernels_record(scene, monkeypatch):
    host = _record(scene, monkeypatch, True)
    dev = _record(scene, monkeypatch, False)
    peak = float(np.max(np.abs(host)))
    worst = float(np.max(np.abs(dev - host)))
    print(f"PASSIVE {scene}: max |device - host| / peak = {worst / peak:.3g}")
    assert peak > 0.0 and worst <= 1e-6 * peak


@pytest.mark.skipif(core.cuda_available(), reason="checks the refusal on a build or machine without CUDA")
def test_cuda_passive_kernels_are_refused_without_cuda_not_run_on_the_host():
    from gpusonar.sonar import SonarModel  # noqa: F401  (the record comes from a shipped scene below)
    cfg = copy.deepcopy(load_scenario_config("flank_passive_moving_ships", expand=False))
    cfg["pings"] = dict(cfg.get("pings") or {}, count=1)
    rec = run_scenario(cfg).records[0]
    p = np.array([[1000.0, 2000.0, 30.0]])
    with pytest.raises(RuntimeError):
        core.synthesize_passive_tones(rec, p, np.array([1.0 + 0j]), None, [(500.0, 1.0, 0.0)], backend=core.Backend.Cuda)
    with pytest.raises(RuntimeError, match="without the Metal backend"):   # sonar-jc0k: a Metal version exists now
        core.synthesize_passive_tones(rec, p, np.array([1.0 + 0j]), None, [(500.0, 1.0, 0.0)], backend=core.Backend.Metal)
