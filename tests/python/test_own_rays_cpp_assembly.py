"""The own tracer's arrival assembly in C++ and many bearing sectors in one call (sonar-pygu, wave 10; the owner,
2026-12-09: "make it all faster and equivalent between cpp and python").

- Every construction's assembly in C++ (libs/sim own_rays.cpp `assemble`: the image beams, the hat / Gaussian / paraxial
  sums, the pair construction, `_pack`'s ordering) against the NumPy reference on one C++ trace, node by node and
  arrival by arrival in the same order: amplitudes to 1e-9 relative, delays to 1e-10 s, bounce counts exactly. Measured
  (one run, 2026-12-09): hat 5.6e-12, Gaussian 5.6e-12, paraxial 2.5e-11, pair 0 (bit for bit; 3.1e-16 with a source pattern).
- Many sectors in one C++ call (`prefetch_arrivals`, `sector_arrivals_batch`, OpenMP over the sectors) against the same
  sectors made one by one: bit for bit (each sector runs the same code alone), and against the NumPy assembly at 1e-9.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from gpusonar.sim import bellhop as bh
from gpusonar.sim import own_rays as orr
from gpusonar.sim.propagation import make_provider


def _have():
    from gpusonar.sim import engine as _engine
    return _engine.HAVE_CPP and hasattr(_engine.core, "sim_own_rays_sectors")


pytestmark = pytest.mark.skipif(not _have(), reason="the extension module has no sim_own_rays_sectors (older than the sources)")

BOTTOM = dict(bottom_speed=1700.0, bottom_density=1.8, bottom_attenuation=0.5)
RD, RR = np.arange(1.0, 100.0, 7.0), np.arange(250.0, 3001.0, 250.0)
PATTERN = [[-90.0, -20.0], [0.0, 0.0], [90.0, -20.0]]


def _env(**kw):
    base = dict(depth=100.0, ssp_depth=[0.0, 30.0, 100.0], ssp_speed=[1510.0, 1505.0, 1490.0], **BOTTOM)
    base.update(kw)
    return bh.OceanEnvironment(**base)


def _equal(a, b, rtol=1e-9, atol_t=1e-10):
    """Node by node, arrival by arrival: the worst relative amplitude difference."""
    worst = 0.0
    assert len(a.depths) == len(b.depths) and len(a.ranges) == len(b.ranges)
    for iz in range(len(a.depths)):
        for ir in range(len(a.ranges)):
            x, y = a.amplitude[iz][ir], b.amplitude[iz][ir]
            assert len(x) == len(y), (iz, ir)
            assert np.array_equal(a.n_surface[iz][ir], b.n_surface[iz][ir])
            assert np.array_equal(a.n_bottom[iz][ir], b.n_bottom[iz][ir])
            assert np.allclose(a.delay[iz][ir], b.delay[iz][ir], rtol=0.0, atol=atol_t)
            assert np.allclose(a.launch_angle[iz][ir], b.launch_angle[iz][ir], rtol=0.0, atol=1e-12)
            assert np.allclose(a.arrival_angle[iz][ir], b.arrival_angle[iz][ir], rtol=0.0, atol=1e-12)
            if len(x):
                assert np.allclose(x, y, rtol=rtol, atol=1e-15)
                worst = max(worst, float(np.max(np.abs(x - y) / np.abs(x))))
    return worst


def _both(monkeypatch, env, construction, full_delay=False, **kw):
    tr = orr.trace_cpp(env, 1000.0, 30.0, RR, n_rays=401, plane_wave=construction == "cerveny")
    if full_delay:
        tr = dict(tr, full_delay=True)
    monkeypatch.setenv("GPUSONAR_OWN_HAT_NUMPY", "1")
    assert not orr.assembly_in_cpp()
    a = orr.arrivals(env, 1000.0, 30.0, RD, RR, traced=dict(tr), construction=construction, **kw)
    monkeypatch.delenv("GPUSONAR_OWN_HAT_NUMPY")
    assert orr.assembly_in_cpp()
    b = orr.arrivals(env, 1000.0, 30.0, RD, RR, traced=dict(tr), construction=construction, **kw)
    return a, b


@pytest.mark.parametrize("construction", ["hat", "gaussian", "cerveny", "pair"])
@pytest.mark.parametrize("variant", ["plain", "pattern", "legacy_d36", "line"])
def test_cpp_assembly_equals_numpy(monkeypatch, construction, variant):
    """Each construction's C++ assembly (with its image beams at the surface and the bed: receivers from 1 m deep)
    against NumPy on one C++ trace; with a source pattern, the legacy D-36 phase convention and a line source."""
    kw = {"pattern": dict(source_pattern=PATTERN), "legacy_d36": dict(reflection_phase="legacy_d36"),
          "line": dict(source_type="line"), "plain": {}}[variant]
    a, b = _both(monkeypatch, _env(), construction, **kw)
    worst = _equal(a, b)
    print(construction, variant, "worst relative amplitude difference", worst)
    if construction == "pair":
        assert np.array_equal(a.n_caustic, b.n_caustic)
        if variant != "pattern":                # the same arithmetic in the same order: bit for bit (measured); the
            assert worst == 0.0                 # pattern's 10^(dB / 20) differs in the last bit (3.1e-16, measured)


@pytest.mark.parametrize("case", ["full_delay", "rigid_top", "geoacoustics", "tube_drt"])
def test_cpp_assembly_equals_numpy_on_the_options(monkeypatch, case):
    """The opt-in `own_delay: full` (hat), a surface table (the image beams' coefficient at the surface), range-dependent
    geoacoustics (at the bed) and the pair construction's `drt` tube, C++ against NumPy."""
    construction, kw, env, full = "hat", {}, _env(), False
    if case == "full_delay":
        full = True
    elif case == "rigid_top":
        env = _env(surface="halfspace", surface_halfspace={"speed": 1600.0, "density": 1.5, "attenuation": 0.3})
    elif case == "geoacoustics":
        geo = [{"speed": 1700.0, "density": 1.8, "attenuation": 0.5, "shear_speed": 0.0, "shear_attenuation": 0.0},
               {"speed": 1600.0, "density": 1.6, "attenuation": 0.8, "shear_speed": 0.0, "shear_attenuation": 0.0},
               {"speed": 1800.0, "density": 2.0, "attenuation": 0.3, "shear_speed": 0.0, "shear_attenuation": 0.0}]
        env = bh.OceanEnvironment(depth=100.0, sound_speed=1500.0, bathymetry=[[0.0, 100.0], [1500.0, 90.0], [3000.0, 100.0]],
                                  geoacoustics_by_range=geo, **BOTTOM)
    else:
        construction, kw = "pair", dict(tube="drt")
    a, b = _both(monkeypatch, env, construction, full_delay=full, **kw)
    print(case, "worst relative amplitude difference", _equal(a, b))


def _sector_providers():
    """An N x 2-D provider over a 3-D bed (a sloping plane: every bearing a different section) and its sectors."""
    prov = make_provider("eigenray", 1500.0, {
        "environment": {"depth": 100.0, "ssp_depth": [0.0, 30.0, 100.0], "ssp_speed": [1510.0, 1505.0, 1490.0],
                        "sediment": "medium_sand"},
        "frequency": 2000.0, "max_range": 2000.0, "range_step": 50.0, "depth_step": 5.0, "paths": "own",
        "bathymetry": {"plane": {"depth": 100.0, "slope": [0.01, 0.004]}}, "azimuth_step_deg": 45.0,
        "bathymetry_step": 50.0}, engine="cpp")
    return prov, [prov.sector_provider_for([0.0, 0.0], b * np.pi / 4.0, quantize=True) for b in range(8)]


def test_many_sectors_in_one_call_equal_the_sectors_one_by_one(monkeypatch):
    """`prefetch_arrivals` (one C++ call, OpenMP over the sectors) against each sector's `arrivals_for` alone (one C++
    call each): bit for bit, at two source depths; and against the NumPy assembly of the separate C++ trace at 1e-9."""
    _, one = _sector_providers()
    singles = [{d: p.arrivals_for(d) for d in (30.0, 12.0)} for p in one]
    _, many = _sector_providers()
    assert orr.prefetch_arrivals(many, [30.0, 12.0]) == 16
    assert orr.prefetch_arrivals(many, [30.0]) == 0                 # held: nothing made twice
    for p, s in zip(many, singles):
        for d in (30.0, 12.0):
            a, b = s[d], p.arrivals_for(d)
            for name in ("amplitude", "delay", "launch_angle", "arrival_angle", "n_surface", "n_bottom"):
                for iz in range(len(a.depths)):
                    for ir in range(len(a.ranges)):
                        assert np.array_equal(getattr(a, name)[iz][ir], getattr(b, name)[iz][ir]), name
    # the NumPy reference: the separate C++ trace with the NumPy assembly
    monkeypatch.setenv("GPUSONAR_OWN_HAT_NUMPY", "1")
    _, ref = _sector_providers()
    worst = 0.0
    for p, q in zip(ref, many):
        worst = max(worst, _equal(p.arrivals_for(30.0), q.arrivals_for(30.0)))
    print("batched against the NumPy assembly, worst relative amplitude difference", worst)


def test_the_sector_loop_of_eigenrays_batches_and_gives_the_same_eigenrays(monkeypatch):
    """`BellhopProvider.eigenrays` over a 3-D bed makes all its sectors in one call (`prefetch_sectors`): the eigenrays
    are those of the sectors made one by one (bit for bit)."""
    prov, _ = _sector_providers()
    ang = np.radians(np.arange(0.0, 360.0, 20.0))
    pts = np.column_stack([1500.0 * np.cos(ang), 1500.0 * np.sin(ang), np.full(len(ang), 40.0)])
    calls = []
    real = orr.prefetch_arrivals
    monkeypatch.setattr(orr, "prefetch_arrivals", lambda provs, d: calls.append(len(provs)) or real(provs, d))
    batched = prov.eigenrays([0.0, 0.0, 30.0], pts)
    assert calls and calls[0] == 8                                   # all eight sectors in the first call
    monkeypatch.setattr(orr, "prefetch_arrivals", real)
    prov1, _ = _sector_providers()
    monkeypatch.setattr(type(prov1), "prefetch_sectors", lambda self, provs, d: 0)
    single = prov1.eigenrays([0.0, 0.0, 30.0], pts)
    assert np.array_equal(batched.delay, single.delay) and np.array_equal(batched.amplitude, single.amplitude)
    assert np.array_equal(batched.valid, single.valid)


def test_the_numpy_switch_still_selects_the_numpy_assembly(monkeypatch):
    """GPUSONAR_OWN_HAT_NUMPY=1 keeps the separate trace and the NumPy assembly (no sector batching)."""
    monkeypatch.setenv("GPUSONAR_OWN_HAT_NUMPY", "1")
    _, provs = _sector_providers()
    assert orr.prefetch_arrivals(provs, [30.0]) == 0
    assert os.environ["GPUSONAR_OWN_HAT_NUMPY"] == "1"


@pytest.mark.parametrize("separation", [0.0, 300.0])
def test_reverberation_over_relief_batches_its_sectors_with_the_same_power(monkeypatch, separation):
    """Reverberation over relief (`reverb_relief.directional_power`, the fan of sector providers) makes its sectors
    PREFETCH_SECTORS bearings at a time in one C++ call: the power, directions and elevation bins are those of the
    sectors made one by one (bit for bit), monostatic and bistatic (the transmitter's own bearing bins)."""
    from gpusonar.sim import bathymetry, reverb_relief
    prov = make_provider("eigenray", 1500.0, {
        "environment": {"depth": 60.0, "sound_speed": 1500.0, "sediment": "medium_sand"},
        "frequency": 2000.0, "max_range": 900.0, "range_step": 25.0, "depth_step": 2.0, "paths": "own", "own_rays": 301},
        engine="cpp")
    bed = bathymetry.plane(60.0, (0.02, -0.01))
    rx, tx = np.array([0.0, 0.0, 20.0]), np.array([separation, 0.0, 25.0])
    times = np.arange(0.05, 1.0, 0.01)
    az = (np.arange(18) + 0.5) * 2.0 * np.pi / 18
    calls = []
    real = orr.prefetch_arrivals
    monkeypatch.setattr(orr, "prefetch_arrivals", lambda p, d: calls.append(len(p)) or real(p, d))
    batched = reverb_relief.directional_power(prov, tx, rx, bed, times, az, frequency=2000.0)
    assert calls and max(calls) >= reverb_relief.PREFETCH_SECTORS
    monkeypatch.setattr(orr.OwnRaysProvider, "prefetch_sectors", lambda self, p, d: 0)
    single = reverb_relief.directional_power(prov, tx, rx, bed, times, az, frequency=2000.0)
    assert batched["power"].sum() > 0.0
    for key in ("power", "direction", "doppler", "elevation_bin"):
        assert np.array_equal(batched[key], single[key]), key
