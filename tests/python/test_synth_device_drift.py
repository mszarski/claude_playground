"""How far the device echo kernel's float32 sums drift from the host's on a dense seabed (sonar-7n1z; runs in the GPU job).

The host kernel and the device kernel both add each (channel, path) pair's samples into a float32 record. The host
adds the pairs in path order; the default device Stage B adds them in path order within path-order segments and then
adds the segments' partial sums (synth_cuda.cu), so on a dense seabed, where many pairs overlap a sample, the two
round differently. Bound (ours): every addition rounds by at most u |partial sum| (u = 2^-24); with speckle (random
phases) the partial sums are of the order of the local RMS of the record, so a sum of N terms drifts like a random walk,
sigma ~ u RMS sqrt(N), and the difference of two orders by sqrt(2) times that. The largest over the millions of samples
of a record is some 5 sigma. The test asks |device - host| <= 8 u sqrt(N) RMS_local at every sample where the local
RMS is above 1e-3 of the record's peak, N being the mean number of pairs that overlap a sample (paths x pulse samples
/ record samples, per channel), and prints the measured largest ratio and the largest difference over the peak.

`sas_minsas_speckle` (390 k points), one ping, always; the dense `sas_minsas_survey` bed (6.2 M points) with
GPUSONAR_DRIFT_SURVEY=1 (its host synthesis takes minutes).
"""

import copy
import os

import numpy as np
import pytest

import gpusonar as gs
from gpusonar.config import load_scenario_config
from gpusonar.sim import simulator

core = gs.core
pytestmark = pytest.mark.skipif(not core.cuda_available(), reason="no CUDA device")
U = 2.0 ** -24


def _one_ping(scene, backend):
    cfg = copy.deepcopy(load_scenario_config(scene, expand=False))
    leg = dict(cfg["platform"]["legs"][0], pings=1)
    cfg["platform"]["legs"] = [leg]
    for item in cfg["scene"]:                 # the point kernel's drift: the point bed, named (the SAS default is the
        if item.get("type") == "seafloor":    # convolution bed since sonar-lnnh)
            item["synthesis"] = "points"
    calls = []
    orig = simulator.core.synthesize_into

    def counted(record, q, *a, **k):
        s = record.samples
        calls.append((len(q), float(record.transmit.waveform.duration * s.sample_rate), int(s.n_samples)))
        return orig(record, q, *a, **k)

    simulator.core.synthesize_into = counted
    try:
        rec = simulator.run_scenario(cfg, backend=backend).records[0]
    finally:
        simulator.core.synthesize_into = orig
    return np.asarray(rec.samples.array), calls


def _local_rms(x, half):
    """[C, N]: RMS of |x| over +-half samples about each sample."""
    p = np.abs(x).astype(float) ** 2
    k = np.ones(2 * half + 1) / (2 * half + 1)
    return np.sqrt(np.stack([np.convolve(row, k, mode="same") for row in p]))


SCENES = ["sas_minsas_speckle"] + (["sas_minsas_survey"] if os.environ.get("GPUSONAR_DRIFT_SURVEY") else [])


@pytest.mark.parametrize("scene", SCENES)
def test_device_sum_drift_on_a_dense_seabed_is_what_float32_justifies(scene):
    host, calls = _one_ping(scene, core.Backend.Host)
    dev, _ = _one_ping(scene, core.Backend.Cuda)
    assert host.shape == dev.shape
    paths, pulse, n_samples = calls[0]
    n_overlap = paths * pulse / n_samples
    rms = _local_rms(host, max(int(pulse), 1))
    peak = float(np.max(np.abs(host)))
    diff = np.abs(dev - host)
    where = rms > 1e-3 * peak
    ratio = float(np.max(diff[where] / rms[where])) if where.any() else 0.0
    bound = 8.0 * U * np.sqrt(n_overlap)
    print(f"DRIFT {scene}: {paths} paths, {pulse:.0f} pulse samples, {n_samples} samples, N = {n_overlap:.0f} pairs a "
          f"sample; max |device - host| / local RMS = {ratio:.3g} (bound {bound:.3g}); max |device - host| / peak = "
          f"{float(diff.max()) / peak:.3g}")
    assert peak > 0.0 and where.any()
    assert ratio <= bound
