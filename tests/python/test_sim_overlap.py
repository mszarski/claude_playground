"""Echo synthesis beside the reverberation on a device backend (sonar-0kor; python/gpusonar/sim/overlap.py).

The records are the ones made in turn, bit for bit: shown on the host backend, where the overlap is switched on for
the test (it is used on CUDA and Metal only), on both simulator engines; a failure in the synthesis reaches the
caller; GPUSONAR_SIM_OVERLAP=0 and stage taps switch it off; the stage timers show the wait. On a CUDA device the
records with and without the overlap agree to the device's own run-to-run rounding (its atomic adds)."""

import copy
import hashlib

import numpy as np
import pytest

from gpusonar import _gpusonar as core
from gpusonar.sim import engine as sim_engine
from gpusonar.sim import overlap, run_scenario, stage_timer
from gpusonar.sim import simulator

from test_sampled_waveform import TIERS, _scenario


def _cfg(pings=2, items=None):
    cfg = _scenario("image_source", {"type": "lfm"}, **copy.deepcopy(TIERS["image_source + reverberation"]))
    cfg["pings"] = {"count": pings, "interval": 0.5}
    cfg["receiver"] = {"adc": True, "ambient_noise": {"model": "wenz"}}
    if items is not None:
        cfg["reverberation"] = copy.deepcopy(items)
    return cfg


# K statistics draw for their texture; a bistatic item and a volume layer take other paths through the setup
MORE_ITEMS = [{"boundary_z": 100.0, "mu_db": -27.0, "statistics": {"model": "k", "shape": 2.0}},
              {"boundary_z": 0.0, "model": "chapman_harris", "wind_speed": 6.0, "geometry": "bistatic"},
              {"model": "volume", "layer": [35.0, 45.0], "sv_db": -70.0}]


def _digests(res):
    return [hashlib.sha256(np.ascontiguousarray(r.samples.array).tobytes()).hexdigest() for r in res.records]


@pytest.fixture
def on_host(monkeypatch):
    monkeypatch.delenv("GPUSONAR_SIM_OVERLAP", raising=False)
    monkeypatch.setattr(overlap, "BACKENDS", overlap.BACKENDS | {core.Backend.Host})


def test_the_overlap_is_for_device_backends_only():
    assert core.Backend.Host not in overlap.BACKENDS
    assert not overlap.enabled(core.Backend.Host, None, True, [{"mu_db": -27.0}])


@pytest.mark.parametrize("eng", [pytest.param("cpp", marks=pytest.mark.skipif(not sim_engine.HAVE_CPP, reason="no C++ simulator")),
                                 "numpy"])
@pytest.mark.parametrize("items", [None, MORE_ITEMS], ids=["lambert_and_surface", "k_bistatic_volume"])
def test_records_with_the_overlap_are_the_records_in_turn_bit_for_bit(monkeypatch, on_host, eng, items):
    calls = []
    real = overlap.start
    monkeypatch.setattr(overlap, "start", lambda *a, **k: (calls.append(1), real(*a, **k)))
    with_overlap = run_scenario(_cfg(items=items), engine=eng)
    assert len(calls) == 2                                  # it did run beside the reverberation, once a ping
    monkeypatch.setenv("GPUSONAR_SIM_OVERLAP", "0")
    in_turn = run_scenario(_cfg(items=items), engine=eng)
    assert len(calls) == 2
    assert _digests(with_overlap) == _digests(in_turn)
    assert [r.metadata.extra_json for r in with_overlap.records] == [r.metadata.extra_json for r in in_turn.records]


def test_the_timers_show_the_synthesis_and_the_wait(monkeypatch, on_host):
    monkeypatch.setenv(stage_timer.ENV, "1")
    res = run_scenario(_cfg(pings=1))
    p = res.timings["pings"][0]
    assert "echo_synthesis_wait" in p["stages"] and "reverberation_series" in p["stages"]
    assert p["detail"]["echo_synthesis.synthesize_into"] > 0.0
    assert abs(sum(p["stages"].values()) - p["wall_s"]) < 1e-5
    monkeypatch.delenv(stage_timer.ENV)
    monkeypatch.setenv("GPUSONAR_SIM_OVERLAP", "0")
    assert _digests(run_scenario(_cfg(pings=1))) == _digests(res)


def test_a_failure_in_the_synthesis_reaches_the_caller(monkeypatch, on_host):
    def broken(*args, **kwargs):
        raise RuntimeError("kernel failed")
    monkeypatch.setattr(simulator.core, "synthesize_into", broken)
    with pytest.raises(RuntimeError, match="kernel failed"):
        run_scenario(_cfg(pings=1))
    assert overlap.prepared() is None                       # nothing left pending for the next ping


def test_taps_and_the_switch_turn_it_off(monkeypatch, on_host, tmp_path):
    from gpusonar import taps
    assert overlap.enabled(core.Backend.Host, None, True, [{"mu_db": -27.0}])
    assert not overlap.enabled(core.Backend.Host, None, True, [])
    assert not overlap.enabled(core.Backend.Host, None, False, [{"mu_db": -27.0}])
    monkeypatch.setitem(taps._sim, "dir", str(tmp_path))
    assert not overlap.enabled(core.Backend.Host, None, True, [{"mu_db": -27.0}])
    monkeypatch.setitem(taps._sim, "dir", None)
    monkeypatch.setenv("GPUSONAR_SIM_OVERLAP", "0")
    assert not overlap.enabled(core.Backend.Host, None, True, [{"mu_db": -27.0}])


@pytest.mark.skipif(not core.cuda_available(), reason="no CUDA device")
def test_on_cuda_the_records_agree_with_the_ones_in_turn_to_the_devices_rounding(monkeypatch):
    monkeypatch.delenv("GPUSONAR_SIM_OVERLAP", raising=False)
    a = run_scenario(_cfg(), backend=core.Backend.Cuda)
    monkeypatch.setenv("GPUSONAR_SIM_OVERLAP", "0")
    b = run_scenario(_cfg(), backend=core.Backend.Cuda)
    for x, y in zip(a.records, b.records):
        x, y = np.asarray(x.samples.array), np.asarray(y.samples.array)
        assert np.max(np.abs(x - y)) <= 1e-5 * np.max(np.abs(y))


def test_on_metal_the_overlap_waits_to_be_asked(monkeypatch):
    """Two threads on the Metal backend at once has never been run on Apple hardware: off there unless asked for."""
    shipped = set(overlap.ASK_FIRST)
    fake = object()
    monkeypatch.setattr(overlap, "BACKENDS", overlap.BACKENDS | {fake})
    monkeypatch.setattr(overlap, "ASK_FIRST", {fake})
    items = [{"mu_db": -27.0}]
    monkeypatch.delenv("GPUSONAR_SIM_OVERLAP", raising=False)
    assert not overlap.enabled(fake, None, True, items)
    monkeypatch.setenv("GPUSONAR_SIM_OVERLAP", "1")
    assert overlap.enabled(fake, None, True, items)
    monkeypatch.setenv("GPUSONAR_SIM_OVERLAP", "0")
    assert not overlap.enabled(fake, None, True, items)
    if hasattr(core.Backend, "Metal"):
        assert core.Backend.Metal in shipped
    if hasattr(core.Backend, "Cuda"):
        assert core.Backend.Cuda not in shipped
