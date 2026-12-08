"""The opt-in lateral (head) wave of the image-source tier (sonar-zbnm, SIM-7): `include_head_wave`.

The expression and its validity lengths are ours (propagation.head_wave_eigenrays); SPARC holds them in
tests/python/test_sparc_oracle.py::test_head_wave_of_the_image_source_tier_against_sparc. Here: off changes nothing,
the two engines agree, the geometry is the Fermat path, the refusals."""

from __future__ import annotations

import math

import numpy as np
import pytest

from gpusonar.sim import engine as sim_engine
from gpusonar.sim.propagation import HEAD_WAVE_VALIDITY, ImageSourceProvider, head_wave_eigenrays

BOT = {"speed": 1700.0, "density": 1.8, "attenuation": 0.4}
PTS = np.array([[100.0, 0.0, 20.0], [200.0, 0.0, 20.0], [60.0, 0.0, 20.0], [150.0, 30.0, 25.0], [80.0, -60.0, 5.0],
                [0.0, 0.0, 20.0], [300.0, 0.0, 35.0]])
SRC = [0.0, 0.0, 10.0]


def _cpp_or_skip():
    try:
        sim_engine.resolve("cpp")
    except sim_engine.EngineUnavailable as exc:
        pytest.skip(str(exc))


def _prov(engine, **kw):
    return ImageSourceProvider(1500.0, 0.0, 30.0, bottom=dict(BOT), max_order=3, frequency=1000.0, engine=engine, **kw)


@pytest.mark.parametrize("engine", ["numpy", "cpp"])
def test_off_is_unchanged_and_on_appends_one_ray(engine):
    if engine == "cpp":
        _cpp_or_skip()
    off = _prov(engine).eigenrays(SRC, PTS)
    on = _prov(engine, include_head_wave=True).eigenrays(SRC, PTS)
    assert on.n_rays == off.n_rays + 1
    for f in ("delay", "amplitude", "launch", "arrival", "n_surface", "n_bottom", "valid"):
        assert np.array_equal(getattr(on, f)[:, :-1], getattr(off, f)), f
    assert np.all(on.n_bottom[:, -1] == 1) and np.all(on.n_surface[:, -1] == 0)


def test_the_engines_agree():
    _cpp_or_skip()
    a = _prov("numpy", include_head_wave=True).eigenrays(SRC, PTS)
    b = _prov("cpp", include_head_wave=True).eigenrays(SRC, PTS)
    assert np.array_equal(a.valid, b.valid) and np.array_equal(a.delay, b.delay)
    assert np.max(np.abs(a.amplitude - b.amplitude)) <= 1e-14 * np.max(np.abs(a.amplitude[:, -1]))
    assert np.array_equal(a.launch, b.launch) and np.array_equal(a.arrival, b.arrival)


def test_geometry_level_and_validity():
    es = head_wave_eigenrays(np.array(SRC), PTS, 1500.0, 30.0, (1700.0, 1.8, 0.0, 1.0), 1000.0)
    n = 1500.0 / 1700.0
    cos_c = math.sqrt(1 - n * n)
    k_w = 2 * math.pi * 1000.0 / 1500.0
    for i, p in enumerate(PTS):
        r = math.hypot(p[0], p[1])
        z = (30.0 - SRC[2]) + (30.0 - p[2])
        length = r - z * n / cos_c
        l_min = max(math.sqrt(max(z, 0.0) / (2 * k_w * (1 - n * n) * cos_c)), 2 * n / (1.8 ** 2 * k_w * (1 - n * n)))
        valid = p[2] < 30.0 and r > 0 and length >= HEAD_WAVE_VALIDITY * l_min
        assert bool(es.valid[i, 0]) == valid, (i, length, l_min)
        if not valid:
            assert es.amplitude[i, 0] == 0
            continue
        # Fermat: the time along water legs at theta_c and the bed at c_b is the least over the crossing points
        assert es.delay[i, 0] == pytest.approx(r / 1700.0 + z * cos_c / 1500.0, rel=1e-15)
        x1 = np.linspace(0.0, r, 20001)
        t_any = np.min(np.hypot(x1, 30.0 - SRC[2]) / 1500.0 + (r - x1 - (30.0 - p[2]) * n / cos_c) / 1700.0
                       + (30.0 - p[2]) / cos_c / 1500.0)
        assert es.delay[i, 0] <= t_any + 1e-9
        mag = 2 * n / (1.8 * k_w * (1 - n * n) * math.sqrt(r) * length ** 1.5)
        assert abs(es.amplitude[i, 0]) == pytest.approx(mag, rel=1e-13)
        assert es.amplitude[i, 0].imag < 0 and es.amplitude[i, 0].real == 0     # -i in exp(+i omega t)
        assert np.allclose(np.linalg.norm(es.launch[i, 0]), 1.0) and es.launch[i, 0, 2] == pytest.approx(cos_c)
        assert es.arrival[i, 0, 2] == pytest.approx(-cos_c)
    assert not es.valid[2, 0] and not es.valid[5, 0] and not es.valid[6, 0]    # near the critical range; r = 0; below the bed
    legacy = head_wave_eigenrays(np.array(SRC), PTS, 1500.0, 30.0, (1700.0, 1.8, 0.0, 1.0), 1000.0, legacy_phase=True)
    assert np.array_equal(legacy.amplitude, np.conj(es.amplitude))
    # reciprocity: source and receiver exchanged (horizontal range and Z unchanged) give the same ray
    back = head_wave_eigenrays(PTS[1], np.array([SRC]), 1500.0, 30.0, (1700.0, 1.8, 0.0, 1.0), 1000.0)
    assert back.amplitude[0, 0] == pytest.approx(es.amplitude[1, 0], rel=1e-13)
    assert back.delay[0, 0] == pytest.approx(es.delay[1, 0], rel=1e-15)
    # the loss along the bed: attenuation dB per wavelength times L / lambda_b, no more
    lossy = head_wave_eigenrays(np.array(SRC), PTS, 1500.0, 30.0, (1700.0, 1.8, 0.5, 1.0), 1000.0)
    length = 200.0 - 30.0 * n / cos_c
    assert 20 * np.log10(abs(es.amplitude[1, 0]) / abs(lossy.amplitude[1, 0])) == pytest.approx(0.5 * length / 1.7, rel=1e-12)


def test_refusals():
    for kw, match in (({"bottom": {"speed": 1450.0, "density": 1.5}}, "faster than the water"),
                      ({"bottom": {"speed": 1700.0, "density": 1.8, "shear_speed": 300.0}}, "FLUID"),
                      ({"frequency": None}, "frequency"),
                      ({"walls": [{"axis": 0, "position": 50.0, "coefficient": 0.5}]}, "walls"),
                      ({"head_wave_validity": -1.0}, "validity")):
        args = dict(bottom=dict(BOT), max_order=3, frequency=1000.0, include_head_wave=True)
        args.update(kw)
        with pytest.raises(ValueError, match=match):
            ImageSourceProvider(1500.0, 0.0, 30.0, **args)
    with pytest.raises(ValueError, match="fluid bottom"):
        ImageSourceProvider(1500.0, 0.0, None, include_head_wave=True, frequency=1000.0, max_order=2)
