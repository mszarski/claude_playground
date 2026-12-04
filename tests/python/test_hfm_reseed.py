"""The echo kernel's HFM re-seed interval (sonar-td8u; the owner, 2026-12-04: "yes build the re-seed switch", then "yes 8
for cpu and cuda, metal stays at 4").

The kernel (libs/sim/include/sonar/sim/synth_kernel.hpp, the host and CUDA backends; synth_metal.metal for Metal) puts the
phase of a hyperbolic sweep exactly every `hfm_reseed_interval` samples and steps it by a second-order recurrence in
between. Held here:
- the default is per backend, set in C++ (`sim::hfm_reseed_default`, `core.synth_hfm_reseed_default`): 8 on host and
  CUDA, 4 on Metal; leaving the key out, giving 8, and giving nothing to the binding make the same host record bit for
  bit; 4 is still selectable (it made every record before the default moved: shown once against digests of the module
  built before, the report of sonar-td8u; no test can hold the old binary) and reaches every kernel call of the ping,
  the direct arrival included;
- 8 and 16 differ from 4 by no more than the bound worked out from the third derivative of the HFM phase
  (docs/PHYSICS_NOTES.md, "HFM re-seed interval"): the recurrence is exact for a quadratic phase and is off at step k of a
  block by phi''' k (k - 1) (k - 2) / 6 cycles; plus the float32 rounding of the stored sample;
- CW, linear sweeps and sampled pulses are not affected: their phase is quadratic and re-seeded every 16 as before;
- values that are not 1, 2, 4, 8 or 16 are refused, in the binding (C++) and in the scenario key (Python), before a run;
- run_scenario reads `synthesis.hfm_reseed_interval`; a record whose HFM echoes used an interval other than 4 says which
  in extra_json (the default's 8 included), so records made at 4 and the others can be told apart.
The NumPy engine has no analytic-pulse synthesis (sim/engine.py: analytic pulses are C++ only), so there is no second
engine to hold equal: on `engine="numpy"` an HFM echo still goes through the C++ kernel and takes the same interval.
Ours."""

import copy
import hashlib
import json
import math

import numpy as np
import pytest

from gpusonar import _gpusonar as core
from gpusonar.sim import run_scenario, simulator

F0, F1, T = 4000.0, 6000.0, 2.0          # the shipped 12 km sweep (configs/sonars/popoto_long_range.yaml, D-256)
FS = 8000.0                              # the 12 km scenes' baseband rate (configs/scenarios/popoto_12km.yaml)
C = 1500.0


def _scenario(waveform=None, kind="baseband", rate=FS, **extra):
    """A 12 km-like HFM echo: four hydrophones of the long-range array, one point mover at 12 km, free field, no noise."""
    cfg = {
        "name": "t", "sonar": "popoto_long_range", "fidelity": "free_field", "seed": 5,
        "sonar_overrides": {"array": {"count": 4},
                            "receive": {"kind": kind, "sample_rate": rate, "window": {"range": [11950.0, 12050.0]}}},
        "environment": {"sound_speed": C, "temperature": 12.0, "salinity": 35.0,
                        "overrides": {"sound_speed_m_s": "a nominal speed for the test geometry"}},
        "platform": {"position": [0.0, 0.0, 10.0], "velocity": [1.5, 0.0, 0.0]},
        "pings": {"count": 1},
        "scene": [{"type": "points", "positions": [[740.0, 12000.0, 4.0]], "velocity": [-6.0, 0.0, 0.0],
                   "target_strength_db": 18.0}],
        "receiver": {"adc": False},
    }
    if waveform is not None:
        cfg["sonar_overrides"]["transmit"] = {"waveform": waveform}
    cfg.update(extra)
    return cfg


def _with(cfg, interval):
    cfg = copy.deepcopy(cfg)
    if interval is not None:
        cfg.setdefault("synthesis", {})["hfm_reseed_interval"] = interval
    return cfg


def _samples(cfg):
    return np.asarray(run_scenario(cfg).records[0].samples.array)


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def stepping_bound(interval, f0=F0, f1=F1, duration=T, fs=FS, doppler=1.01):
    """Largest phase error (rad) the recurrence leaves at `interval`, relative to exact: 2 pi phi''' (B-1)(B-2)(B-3)/6,
    phi''' = 2 k^2 f^3 (du/dt)^3 / fs^3 cycles a sample cubed at the sweep's top frequency, k = (1/f1 - 1/f0) / T.
    `doppler` bounds du/dt (closing speeds here are under 8 m/s: 1 + 2 v / c < 1.011)."""
    k = (1.0 / f1 - 1.0 / f0) / duration
    phi3 = 2.0 * k * k * max(f0, f1) ** 3 * doppler ** 3 / fs ** 3
    b = interval
    return 2.0 * math.pi * phi3 * max(b - 1, 0) * max(b - 2, 0) * max(b - 3, 0) / 6.0


F32 = 2.0 ** -23                          # the stored sample's rounding, both records: 2 x 2^-24 of the peak at most


def _note(rec):
    return json.loads(rec.metadata.extra_json or "{}").get("gpusonar", {}).get("hfm_reseed_interval")


def test_the_default_is_eight_on_host_and_cuda_and_four_on_metal():
    assert core.synth_hfm_reseed_default(core.Backend.Host) == 8
    assert core.synth_hfm_reseed_default(core.Backend.Cuda) == 8
    assert core.synth_hfm_reseed_default(core.Backend.Metal) == 4


def test_the_host_default_is_eight_and_four_is_still_selectable():
    cfg = _scenario()
    base = run_scenario(cfg).records[0]
    a = np.asarray(base.samples.array)
    assert np.max(np.abs(a)) > 0.0
    assert _sha(_samples(_with(cfg, 8))) == _sha(a)
    assert _note(base) == 8                              # the interval used, not 4: the note says so
    legacy = run_scenario(_with(cfg, 4)).records[0]
    assert _sha(legacy.samples.array) != _sha(a)
    assert _note(legacy) is None                         # 4, as every record before the default moved


@pytest.mark.parametrize("interval", [8, 16])
def test_a_longer_interval_stays_inside_the_third_derivative_bound(interval):
    cfg = _scenario()
    base = _samples(_with(cfg, 4))
    other = _samples(_with(cfg, interval))
    d = np.max(np.abs(other - base)) / np.max(np.abs(base))
    bound = stepping_bound(interval) + stepping_bound(4) + F32
    assert 0.0 < d <= bound, f"interval {interval}: max |x - x4| / peak {d:.3e}, bound {bound:.3e}"
    rec = run_scenario(_with(cfg, interval)).records[0]
    assert json.loads(rec.metadata.extra_json)["gpusonar"]["hfm_reseed_interval"] == interval


def test_sixteen_differs_more_than_eight_as_the_cube_says():
    cfg = _scenario()
    base = _samples(_with(cfg, 4))
    rms = lambda a: float(np.sqrt(np.mean(np.abs(a) ** 2)))             # noqa: E731
    r8 = rms(_samples(_with(cfg, 8)) - base) / rms(base)
    r16 = rms(_samples(_with(cfg, 16)) - base) / rms(base)
    # rms over a block of k(k-1)(k-2)/6: 14.8 (8) and 180.8 (16), a ratio of 12.3; the float32 floor narrows it.
    assert r16 > 3.0 * r8 > 0.0


@pytest.mark.parametrize("waveform", [{"type": "lfm", "f_start": 4000.0, "f_stop": 6000.0, "duration": 2.0},
                                      {"type": "cw", "f_start": 5000.0, "f_stop": 5000.0, "duration": 0.5},
                                      {"type": "sampled", "source": "lfm", "f_start": 4000.0, "f_stop": 6000.0,
                                       "duration": 0.5}])
def test_pulses_that_are_not_hfm_are_not_touched(waveform):
    cfg = _scenario(waveform)
    base = _samples(cfg)
    assert np.max(np.abs(base)) > 0.0
    for interval in (1, 4, 8, 16):
        assert _sha(_samples(_with(cfg, interval))) == _sha(base)
    assert _note(run_scenario(_with(cfg, 16)).records[0]) is None
    assert _note(run_scenario(cfg).records[0]) is None


def test_an_exact_phase_every_sample_is_closer_to_exact_than_four():
    """Interval 1 evaluates the phase at every sample: what is left of 4 against it is 4's own stepping."""
    cfg = _scenario()
    exact = _samples(_with(cfg, 1))
    d4 = np.max(np.abs(_samples(_with(cfg, 4)) - exact)) / np.max(np.abs(exact))
    assert d4 <= stepping_bound(4) + F32


def test_real_passband_at_the_boards_rate_is_inside_its_own_bound():
    cfg = _scenario(kind="real", rate=102400.0)
    base = _samples(_with(cfg, 4))
    d = np.max(np.abs(_samples(_with(cfg, 16)) - base)) / np.max(np.abs(base))
    assert d <= stepping_bound(16, fs=102400.0) + stepping_bound(4, fs=102400.0) + F32


@pytest.mark.parametrize("bad", [0, 3, 5, 12, 32, 64, -4, 2.5, "8", True])
def test_other_values_are_refused_before_a_run(bad):
    with pytest.raises(ValueError, match="hfm_reseed_interval"):
        run_scenario(_with(_scenario(), bad))
    with pytest.raises(ValueError, match="hfm_reseed_interval"):
        simulator.check_hfm_reseed_interval(bad)


def test_the_binding_takes_the_interval_and_refuses_others():
    rec = run_scenario(_scenario()).records[0]
    s = rec.samples
    kind = s.kind
    s.array = np.zeros_like(np.asarray(s.array))
    s.kind = kind
    rec.samples = s
    q = np.array([[740.0, 12000.0, 4.0]])
    amp = np.array([1.0 + 0.0j])
    out = {}
    for interval in (None, 4, 8, 16):
        r = rec.copy()
        kw = {} if interval is None else {"hfm_reseed_interval": interval}
        core.synthesize_into(r, q, q, amp, **kw)
        out[interval] = np.asarray(r.samples.array)
    assert _sha(out[None]) == _sha(out[8])              # None: the host's default
    assert _sha(out[4]) != _sha(out[8]) and _sha(out[16]) != _sha(out[8])
    for bad in (0, 3, 32, -1):
        with pytest.raises(ValueError, match="hfm_reseed_interval"):
            core.synthesize_into(rec.copy(), q, q, amp, hfm_reseed_interval=bad)


def test_simulate_ping_refuses_a_bad_interval_by_name():
    with pytest.raises(ValueError, match="simulate_ping: hfm_reseed_interval"):
        simulator.check_hfm_reseed_interval(7, "simulate_ping: hfm_reseed_interval")


def test_the_ping_s_interval_reaches_the_direct_arrival():
    """A one-way kernel call (sim/sources.py: the direct arrival) takes the ping's interval: 4 reproduces the records
    made before the default moved there too."""
    cfg = _scenario(scene=[])
    cfg["sonar_overrides"]["transmit"] = {"direct_path": {"boundaries": False}}
    cfg["sonar_overrides"]["receive"]["window"] = {"range": [5.0, 300.0]}
    base = _samples(cfg)
    assert np.max(np.abs(base)) > 0.0
    assert _sha(_samples(_with(cfg, 8))) == _sha(base)
    assert _sha(_samples(_with(cfg, 4))) != _sha(base)


@pytest.mark.skipif(not core.cuda_available(), reason="no CUDA device")
@pytest.mark.parametrize("interval", [None, 4, 8, 16])
def test_on_cuda_the_interval_is_the_hosts_to_the_devices_rounding(interval):
    """Host and CUDA at the same interval; None: each backend's default, 8 on both."""
    cfg = _with(_scenario(), interval)
    host = _samples(cfg)
    cuda = np.asarray(run_scenario(cfg, backend=core.Backend.Cuda).records[0].samples.array)
    assert np.max(np.abs(cuda - host)) <= 1e-5 * np.max(np.abs(host))
