"""The reverberation's power setup over the arrival pairs that carry power (sonar-0kor): `reverb.reverberation_power`
gives what it gave before (every pair over every ring, kept in reverb_reference.py) bit for bit, with and without beam
patterns and absorption, for each law a scenario can name, over image-source and Bellhop arrivals; and whole records
are the same bit for bit on both simulator engines."""

import copy
import hashlib

import numpy as np
import pytest

from gpusonar.sim import reverb, run_scenario
from gpusonar.sim import engine as sim_engine
from gpusonar.sim.bellhop import BellhopProvider, OceanEnvironment, find_bellhop
from gpusonar.sim.propagation import ImageSourceProvider

import reverb_reference as ref
from test_sampled_waveform import TIERS, _scenario

needs_bellhop = pytest.mark.skipif(find_bellhop() is None, reason="needs Bellhop (GPUSONAR_BELLHOP)")


def _bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape
    assert a.tobytes() == b.tobytes()


def _pattern():
    rot = np.eye(3)

    class E:
        beamwidth_az, beamwidth_el, boresight = np.radians(20.0), np.radians(12.0), (0.0, 1.0, 0.0)

    g = reverb.element_power_pattern(E, rot)
    az = (np.arange(72) + 0.5) * 2.0 * np.pi / 72
    return az, g, g


LAWS = {
    "lambert": None,
    "chapman_harris": reverb.chapman_harris_strength(6.0, 5000.0),
    "volume": reverb.volume_layer_strength(-70.0, 10.0),
}


def _providers():
    out = [("image_source", ImageSourceProvider(1500.0, surface_z=0.0, bottom_z=100.0, max_order=3,
                                                bottom={"speed": 1650.0, "density": 1.9, "attenuation": 0.8}))]
    if find_bellhop() is not None:
        env = OceanEnvironment(depth=100.0, sound_speed=1500.0, bottom_speed=1650.0, bottom_density=1.9, bottom_attenuation=0.8)
        out.append(("bellhop", BellhopProvider(env, 5000.0, 3000.0, range_step=40.0, depth_step=2.0)))
    return out


@pytest.mark.parametrize("law", list(LAWS))
@pytest.mark.parametrize("with_pattern", [False, True])
@pytest.mark.parametrize("boundary_z", [100.0, 0.0])
def test_the_power_setup_is_the_one_before_bit_for_bit(law, with_pattern, boundary_z):
    times = np.arange(0.2, 3.6, 2e-3)
    for name, prov in _providers():
        for absorption in (0.0, 1.2e-3):
            kw = dict(absorption_db_per_m=absorption, min_range=50.0, strength=LAWS[law],
                      pattern=_pattern() if with_pattern else None)
            new = reverb.reverberation_power(prov, (0.0, 0.0, 10.0), boundary_z, times, -27.0, **kw)
            old = ref.reverberation_power(prov, (0.0, 0.0, 10.0), boundary_z, times, -27.0, **kw)
            assert np.any(new > 0), name
            _bits(new, old)


def _digests(res):
    return [hashlib.sha256(np.ascontiguousarray(r.samples.array).tobytes()).hexdigest() for r in res.records]


ITEMS = [{"boundary_z": 100.0, "mu_db": -27.0},
         {"boundary_z": 0.0, "model": "chapman_harris", "wind_speed": 6.0},
         {"boundary_z": 0.0, "model": "kraus_surface", "wind_speed": 6.0},
         {"boundary_z": 0.0, "model": "bubble_layer_surface", "wind_speed": 6.0},
         {"boundary_z": 100.0, "model": "fluid_sediment", "sediment": "medium_sand"},
         {"boundary_z": 100.0, "model": "searay_bottom", "bottom_type": "sand"}]


@pytest.mark.parametrize("eng", [pytest.param("cpp", marks=pytest.mark.skipif(not sim_engine.HAVE_CPP, reason="no C++ simulator")),
                                 "numpy"])
@pytest.mark.parametrize("tier", ["image_source", pytest.param("eigenray", marks=needs_bellhop)])
def test_records_are_the_same_bit_for_bit_on_either_engine(monkeypatch, eng, tier):
    cfg = _scenario(tier, {"type": "lfm"}, **copy.deepcopy(TIERS["image_source + reverberation" if tier == "image_source" else tier]))
    cfg["reverberation"] = copy.deepcopy(ITEMS)
    cfg["pings"] = {"count": 2, "interval": 0.5}
    new = run_scenario(copy.deepcopy(cfg), engine=eng)
    monkeypatch.setattr(reverb, "reverberation_power", ref.reverberation_power)
    old = run_scenario(copy.deepcopy(cfg), engine=eng)
    assert _digests(new) == _digests(old)
