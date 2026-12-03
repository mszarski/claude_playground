"""Checks restored from tests/python/test_hfm_baseline.py (audit 2026-12-03 item 1): 607b099 (sonar-o6tv) replaced
`test_both_engines_refuse_the_linear_sweeps_range_doppler_correction_on_a_sampled_pulse` and with it lost the linear
sweep's factor check (f0 T / B = 2.5 s for popoto_long_range's 4-6 kHz sweep cut to 1 s) and the run of the range-Doppler
correction on an LFM record in both engines. The builds that still transmit a linear sweep (popoto_static_2x32,
popoto_static_3x32, popoto_testauv_1x32: 0.1 s) depend on it. Nothing here contradicts the owner-approved change: an
analytic HFM's factor (f_stop T / B) and the default `range_doppler: full` are held in test_hfm_baseline.py."""

import pytest

from gpusonar import buildspec as bs
from gpusonar import core, detect
from gpusonar.live import LiveChain
from gpusonar.sonar import SonarModel

RECEIVE = {"kind": "baseband", "sample_rate": 8.0e+3, "window": {"range": [11300.0, 11600.0]}}


def _lfm_record(duration_s: float):
    return SonarModel.load("popoto_long_range", {"transmit": {"waveform": {"type": "lfm", "duration": duration_s}},
                                                 "receive": RECEIVE}).make_record(core.Pose())


@pytest.mark.parametrize("engine", ["python", "cpp"])
@pytest.mark.parametrize("mode", ["ownship", "full"])
def test_a_linear_sweep_is_corrected_as_before(engine, mode):
    lfm = _lfm_record(1.0)
    assert lfm.transmit.waveform.type == core.WaveformType.Lfm
    assert detect.lfm_range_doppler_factor(lfm.transmit.waveform) == pytest.approx(2.5)           # f0 T / B = 5 kHz x 1 s / 2 kHz
    assert detect.sweep_range_doppler_factor(lfm.transmit.waveform) == pytest.approx(2.5)
    with LiveChain({"engine": engine, "range_doppler": mode}) as chain:
        chain.process(lfm.copy())


@pytest.mark.parametrize("build", ["popoto_static_2x32", "popoto_static_3x32", "popoto_testauv_1x32"])
def test_the_builds_that_keep_the_linear_sweep_have_its_factor(build):
    sonar = bs.names(bs.load(build))["sonar"]
    rec = SonarModel.load(sonar).make_record(core.Pose())
    w = rec.transmit.waveform
    assert w.type == core.WaveformType.Lfm and w.duration == pytest.approx(0.1)
    want = 0.5 * (w.f_start + w.f_stop) * w.duration / (w.f_stop - w.f_start)
    assert detect.lfm_range_doppler_factor(w) == pytest.approx(want) == pytest.approx(detect.sweep_range_doppler_factor(w))
    assert want == pytest.approx(0.25)                                                            # 5 kHz x 0.1 s / 2 kHz
