"""The blocked host receiver must reproduce the original whole-array NumPy expressions."""
from unittest.mock import patch

import numpy as np

from gpusonar.sim import receiver


def test_real_adc_preserves_bits_clipping_and_half_steps():
    # The rows and the end of the frame each straddle a block boundary.
    for bits, full_scale in ((1, 1.0), (12, 1.0), (16, 0.019), (24, 2.5), (32, 1.0)):
        levels = 2 ** (bits - 1)
        step = full_scale / levels
        x = np.random.default_rng(173).uniform(-2 * full_scale, 2 * full_scale, (3, 65537)).astype(np.float32)
        x[:, -12:] = [-np.inf, -full_scale, -1.5 * step, -step, -0.5 * step, -0., 0., 0.5 * step,
                      step, 1.5 * step, full_scale, np.inf]
        x.flags.writeable = False
        expected = (np.clip(np.rint(x / step), -levels, levels - 1) * step).astype(np.float32)
        actual, scale = receiver.quantise(x, bits, full_scale)
        assert scale == step and actual.dtype == expected.dtype and actual.shape == x.shape
        assert actual.tobytes() == expected.tobytes()


def test_adc_temporary_size_is_bounded():
    sizes = []
    rint = np.rint

    def observe(a, *args, **kwargs):
        sizes.append(a.size)
        return rint(a, *args, **kwargs)

    x = np.ones((3, 65537), dtype=np.float32)
    with patch.object(np, "rint", observe):
        receiver.quantise(x, 16, 1.0)
    assert sum(sizes) == x.size and max(sizes) <= 65536


def test_adc_keeps_strided_and_complex_semantics():
    rng = np.random.default_rng(42)
    x = rng.standard_normal((3, 131074))
    step = 1.0 / 2048

    def q(v):
        return np.clip(np.rint(v / step), -2048, 2047) * step

    for samples in (x, x.astype(np.float32)[:, ::2], (x + 1j * x[:, ::-1]).astype(np.complex64)):
        if np.iscomplexobj(samples):
            expected = (q(samples.real) + 1j * q(samples.imag)).astype(np.complex64)
        else:
            expected = q(samples).astype(np.float32)
        actual, scale = receiver.quantise(samples, 12, 1.0)
        assert scale == step and actual.tobytes() == expected.tobytes()


def test_adc_record_storage_and_samples_on_each_engine():
    from gpusonar import StorageType
    from gpusonar.sim import Scene, engine, make_pose, simulate_ping
    from gpusonar.sonar import SonarModel

    sonar = SonarModel.load("flank_32", {"receive": {"window": {"range": [100.0, 200.0]}}})
    for name in (["numpy", "cpp"] if engine.HAVE_CPP else ["numpy"]):
        def ping(adc):
            return simulate_ping(sonar, make_pose(), Scene(), noise_rms=0.01, adc=adc,
                                 rng=np.random.default_rng(145), engine=name)

        raw = ping(False).samples.array
        assert raw.size > 65536
        rec = ping(True)
        step = rec.metadata.adc_full_scale / 2 ** 23
        expected = (np.clip(np.rint(raw / step), -2 ** 23, 2 ** 23 - 1) * step).astype(np.float32)
        assert rec.samples.storage == StorageType.Int32
        assert rec.samples.storage_scale == step
        assert rec.samples.array.tobytes() == expected.tobytes()
