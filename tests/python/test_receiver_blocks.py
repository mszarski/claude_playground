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


def test_large_white_noise_bounds_draws_and_preserves_rng_state():
    from gpusonar.sim import parallel_normal

    # Cross the production block boundary with a nonempty tail, starting partway
    # through a stream with a buffered half word.
    x = np.random.default_rng(8).standard_normal((5, 838863), dtype=np.float32)
    x.flags.writeable = False
    calls = []
    draw = parallel_normal.standard_normal

    def observe(rng, buf):
        calls.append(buf.size)
        return draw(rng, buf)

    for cast_first in (False, True):
        calls.clear()
        rng = np.random.default_rng(59)
        ref = np.random.default_rng(59)
        for g in (rng, ref):
            g.integers(0, 32, dtype=np.uint32)
        noise = 0.0123 * ref.standard_normal(x.shape)
        expected = x + noise.astype(x.dtype) if cast_first else (x + noise).astype(x.dtype)
        del noise
        with patch.object(parallel_normal, "standard_normal", observe):
            if cast_first:
                actual = receiver.add_real_noise(x, 0.0123, rng, cast_first=True)
            else:
                actual = receiver.add_noise(x, 0.0123, rng)
        assert rng.bit_generator.state == ref.bit_generator.state
        assert actual.shape == x.shape and actual.dtype == x.dtype
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        assert sum(calls) == x.size and max(calls) <= 2 ** 22


def test_noise_blocks_keep_white_and_self_noise_streams_on_each_engine():
    from gpusonar.sim import Scene, engine, make_pose, simulate_ping
    from gpusonar.sonar import SonarModel

    sonar = SonarModel.load("flank_32", {"receive": {"window": {"range": [100.0, 200.0]}}})
    for name in (["numpy", "cpp"] if engine.HAVE_CPP else ["numpy"]):
        def ping(block):
            rng, own = np.random.default_rng(31), np.random.default_rng(32)
            with patch.object(receiver, "_NOISE_BLOCK", block):
                rec = simulate_ping(sonar, make_pose(), Scene(), noise_rms=0.001, rng=rng, adc=False,
                                    self_noise={"level_db": 36.0}, self_noise_rng=own, engine=name)
            return rec.samples.array.tobytes(), rng.bit_generator.state, own.bit_generator.state

        assert ping(8191) == ping(2 ** 22)


def test_zero_noise_does_not_advance_the_generator():
    x = np.ones((3, 11), dtype=np.float32)
    rng = np.random.default_rng(183)
    state = rng.bit_generator.state
    assert receiver.add_noise(x, 0.0, rng) is x
    assert state == rng.bit_generator.state


def test_white_noise_keeps_other_generators_and_sample_layouts():
    # MT19937 uses parallel_normal's serial fallback. Strided and complex arrays
    # retain their whole-frame draws, including the real-before-imaginary order.
    x = np.random.default_rng(452).standard_normal((5, 71), dtype=np.float32)
    for data in (x, x[:, ::2], x.astype(np.complex64)):
        ref = np.random.Generator(np.random.MT19937(703))
        rng = np.random.Generator(np.random.MT19937(703))
        noise = ref.standard_normal(data.shape)
        if np.iscomplexobj(data):
            noise = noise + 1j * ref.standard_normal(data.shape)
        expected = (data + 0.23 * noise).astype(data.dtype)
        with patch.object(receiver, "_NOISE_BLOCK", 17):
            actual = receiver.add_noise(data, 0.23, rng)
        assert actual.tobytes() == expected.tobytes()
        np.testing.assert_array_equal(rng.standard_normal(64), ref.standard_normal(64))
