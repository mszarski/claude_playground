"""reverb_bistatic.ComponentSum.add's sums in C++ (sonar-7n1z) against the NumPy code they replace.

On the C++ engine `ComponentSum.add` hands its sums to `sim_component_sum_add` (libs/sim/src/reverb_components.cpp).
Every sum NumPy made with `bincount` (each bin's weights added to 0.0 in input order, then the sum added to the table)
is made the same way, so the tables, the component ids and `result()` are NumPy's to the bit (np.array_equal), with or
without Doppler bins (components made as they are met, the tables grown), with a Doppler variance, and with
contributions NumPy drops (zero, negative or NaN power, times before or after the window, NaN times)."""

import numpy as np
import pytest

from gpusonar.sim import engine as sim_engine
from gpusonar.sim import reverb_bistatic as rb

pytestmark = pytest.mark.skipif(not sim_engine.HAVE_CPP, reason="the module has no C++ simulator")


def _calls(rng, n_calls, n, n_az, n_el, n_t, with_variance):
    for _ in range(n_calls):
        base = rng.integers(0, n_az * n_el, n)
        shift = rng.normal(0.0, 40.0, n)
        tp = rng.uniform(-3.0, n_t + 2.0, n)
        tp[rng.random(n) < 0.01] = np.nan
        power = rng.exponential(1.0, n)
        power[rng.random(n) < 0.05] = 0.0
        power[rng.random(n) < 0.02] = -1.0
        power[rng.random(n) < 0.01] = np.nan
        tp[:5] = np.floor(tp[:5])                                   # exactly on a bin
        direction = rng.normal(size=(n, 3))
        var = rng.exponential(4.0, n) if with_variance else None
        yield base, shift, tp, power, direction, var


@pytest.mark.parametrize("bins,with_variance", [((0.0, 1.0, 1), False), ((-120.0, 10.0, 24), True),
                                                ((-120.0, 10.0, 24), False)], ids=["no_doppler", "doppler_var", "doppler"])
def test_cpp_sums_are_numpy_s_to_the_bit(bins, with_variance):
    n_az, n_el, n_t = 40, 3, 200
    sums = {}
    for eng in ("numpy", "cpp"):
        cs = rb.ComponentSum(n_az, n_el, n_t, bins, engine=eng)
        assert cs._cpp == (eng == "cpp")
        for args in _calls(np.random.default_rng(5), 60, 700, n_az, n_el, n_t, with_variance):
            cs.add(*args)
        sums[eng] = cs
    x, y = sums["numpy"], sums["cpp"]
    if bins[2] > 1:
        assert x.capacity > 1024                                    # the tables grew while adding
    for name in ("power", "weight", "moment", "variance"):
        assert np.array_equal(getattr(x, name), getattr(y, name)), name
    assert x.ids == y.ids
    rx, ry = x.result(), y.result()
    assert rx.keys() == ry.keys()
    for key in rx:
        assert np.array_equal(rx[key], ry[key], equal_nan=rx[key].dtype.kind == "f"), key
    assert all(not s.any() for s in y._scratch)                     # the scratch is left zero


def test_numpy_engine_keeps_the_numpy_code(monkeypatch):
    monkeypatch.setenv("GPUSONAR_SIM_ENGINE", "numpy")
    assert not rb.ComponentSum(4, 1, 10, (0.0, 1.0, 1))._cpp
