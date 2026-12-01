"""sonar-j1f9 (follow-ups to D-242): batched multi-hypothesis backprojection, across-ping filter-bank caching (host and
device), stacked elevation rows (`2x32`, `3x32`) in the batched sweep bank, and resident device combined maps handed
directly to `multiscale_detect` without host-to-device re-upload.
"""

import json

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import doppler, elevation
from gpusonar.live import LiveChain
from gpusonar.sim import Scene, make_pose, simulate_ping
from gpusonar.sonar import SonarModel

core = gs.core
C = 1500.0
BASEBAND = {"kind": "baseband", "sample_rate": 8.0e3}
LFM_1S = {"type": "lfm", "source": None, "duration": 1.0}
CHAIN = {"bearings_deg": [-36.0, 36.0, 2.0], "backend": "host"}
MAX = {"mode": "sweep_bank", "max_range_rate_m_s": 1.5, "report": True}
CFAR = dict(MAX, combine="cfar")
needs_cuda = pytest.mark.skipif(not core.cuda_available(), reason="no CUDA device")
strip = lambda r: {k: v for k, v in r.items() if k != "processing_seconds"}  # noqa: E731


def make_ping(sonar_name="popoto_long_range", window=(200.0, 520.0), target=(0.0, 360.0, 60.0), velocity=(0.0, 1.2, 0.0),
              own_vel=(0.0, 0.0, 0.0), sound_speed=C, sample_rate=8.0e3, waveform=None, seed=7, sequence=0):
    rx = {"kind": "baseband", "sample_rate": float(sample_rate), "window": {"range": list(window)}}
    wf = dict(LFM_1S, **(waveform or {}))
    sonar = SonarModel.load(sonar_name, {"receive": rx, "transmit": {"waveform": wf}})
    scene = Scene().add_points([list(target)], velocity=velocity, target_strength_db=10.0)
    pose = make_pose(position=(0.0, 0.0, 60.0), velocity=own_vel)
    return simulate_ping(sonar, pose, scene, environment={"sound_speed": float(sound_speed)}, noise_rms=1e-4, adc=False,
                         absorption_model="none", rng=np.random.default_rng(seed), sequence=sequence,
                         time_ns=sequence * 2_000_000_000)


def run_reports(cfg, recs):
    with LiveChain(cfg) as chain:
        return [strip(chain.process(r.copy())) for r in recs]


def same_detections(a, b):
    assert a.get("rows") == b.get("rows")
    assert len(a["detections"]) == len(b["detections"]), (a["detections"], b["detections"])
    for x, y in zip(a["detections"], b["detections"]):
        assert x["range_m"] == pytest.approx(y["range_m"], abs=0.05)
        assert x["bearing_deg"] == pytest.approx(y["bearing_deg"], abs=0.05)
        assert x["snr_db"] == pytest.approx(y["snr_db"], abs=0.05)
        assert x.get("range_rate_m_s") == pytest.approx(y.get("range_rate_m_s"), abs=1.0e-5)
        if "elevation_deg" in x or "elevation_deg" in y:
            assert x.get("elevation_deg") == pytest.approx(y.get("elevation_deg"), abs=0.1)


# --- (a) across-ping filter-bank caching and key invalidation ----------------------------------------------------------

@pytest.mark.parametrize("batched_mode", ["on", "off"])
@pytest.mark.parametrize("combine", ["max", "cfar"])
def test_filter_cache_hits_on_repeated_pings_and_is_bit_identical_to_cold_cache(batched_mode, combine):
    dop_cfg = dict(MAX if combine == "max" else CFAR, batched=batched_mode)
    cfg = dict(CHAIN, engine="cpp", doppler=dop_cfg)
    p0 = make_ping(seed=10, sequence=0)
    p1 = make_ping(seed=11, sequence=1)

    core.clear_doppler_filter_cache()
    core.doppler_profile(reset=True)
    with LiveChain(cfg) as chain:
        cold_r0 = strip(chain.process(p0.copy()))
        cold_map0 = np.array(chain._cpp.last_map()[0])
        cold_which0 = np.array(chain._cpp.last_hypotheses()[0])
        prof1 = core.doppler_profile(reset=False)
        assert prof1["filter_misses"] == 1 and prof1["filter_hits"] == 0

        _ = chain.process(p1.copy())
        prof2 = core.doppler_profile(reset=True)
        assert prof2["filter_misses"] == 1 and prof2["filter_hits"] == 1

    # Re-running ping 0 against the warm filter cache must match the cold run bit for bit.
    with LiveChain(cfg) as chain:
        warm_r0 = strip(chain.process(p0.copy()))
        warm_map0 = np.array(chain._cpp.last_map()[0])
        warm_which0 = np.array(chain._cpp.last_hypotheses()[0])
    prof3 = core.doppler_profile(reset=True)
    assert prof3["filter_misses"] == 0 and prof3["filter_hits"] == 1
    assert json.dumps(warm_r0, sort_keys=True) == json.dumps(cold_r0, sort_keys=True)
    assert np.array_equal(warm_map0, cold_map0)
    assert np.array_equal(warm_which0, cold_which0)


def test_filter_cache_invalidates_when_waveform_rate_sound_speed_or_hypotheses_change():
    cfg = dict(CHAIN, engine="cpp", doppler=dict(MAX, batched="on"))
    base_ping = make_ping(seed=20)

    core.clear_doppler_filter_cache()
    core.doppler_profile(reset=True)
    run_reports(cfg, [base_ping])
    assert core.doppler_profile(reset=True)["filter_misses"] == 1

    # Repeat identical parameters -> cache hit.
    run_reports(cfg, [base_ping])
    p = core.doppler_profile(reset=True)
    assert p["filter_hits"] == 1 and p["filter_misses"] == 0

    # Each distinct parameter change must miss the bank cache rather than reusing stale filters.
    variants = [
        (cfg, make_ping(seed=21, waveform={"duration": 0.8})),                  # pulse duration
        (cfg, make_ping(seed=22, waveform={"f_stop": 6200.0})),                 # bandwidth
        (cfg, make_ping(seed=23, waveform={"window_alpha": 0.25})),             # taper
        (cfg, make_ping(seed=24, sample_rate=10.0e3)),                          # sample rate
        (cfg, make_ping(seed=25, sound_speed=1512.0)),                          # sound speed
        (dict(CHAIN, engine="cpp", doppler=dict(MAX, batched="on", max_range_rate_m_s=2.2)), base_ping),  # rates span
        (dict(CHAIN, engine="cpp", doppler=dict(MAX, batched="on", step_m_s=0.3)), base_ping),            # rates step
    ]
    for v_cfg, v_ping in variants:
        run_reports(v_cfg, [v_ping])
        prof = core.doppler_profile(reset=True)
        assert prof["filter_misses"] == 1 and prof["filter_hits"] == 0


# --- (b) & (c) stacked elevation rows (`2x32`, `3x32`) in the batched sweep bank ---------------------------------------

@pytest.mark.parametrize("sonar_name,want_rows", [("popoto_long_range_2row", 2), ("popoto_long_range_3row", 3)])
@pytest.mark.parametrize("combine", ["max", "cfar"])
def test_stacked_rows_batched_sweep_bank_matches_loop_bit_for_bit_on_host(sonar_name, want_rows, combine):
    dop_base = MAX if combine == "max" else CFAR
    recs = [make_ping(sonar_name=sonar_name, window=(720.0, 1060.0), target=(30.0, 900.0, 45.0), velocity=(0.0, 1.1, 0.0),
                      seed=30, sequence=0)]
    elev = {"gradient_sigma_per_s": 0.0}

    def run_with_maps(dop):
        c = dict(CHAIN, engine="cpp", elevation=elev, blanking={"recovery_s": 0.04, "mode": "ignore"}, doppler=dop)
        with LiveChain(c) as chain:
            reps = [strip(chain.process(r.copy())) for r in recs]
            power, ranges, _ = chain._cpp.last_map()
            which, rates = chain._cpp.last_hypotheses()
            return reps, np.array(power), np.array(ranges), np.array(which), list(rates)

    core.doppler_profile(reset=True)
    want_reps, want_power, want_ranges, want_which, want_rates = run_with_maps(dict(dop_base, batched="off"))
    loop_prof = core.doppler_profile(reset=True)
    assert loop_prof["batched_calls"] == 0
    assert want_reps[0]["rows"] == want_rows and len(want_reps[0]["detections"]) >= 1

    for batch in (None, 2):
        got_reps, got_power, got_ranges, got_which, got_rates = run_with_maps(dict(dop_base, batched="on", batch=batch))
        batch_prof = core.doppler_profile(reset=True)
        assert batch_prof["batched_calls"] == len(recs)
        assert json.dumps(got_reps, sort_keys=True) == json.dumps(want_reps, sort_keys=True), batch
        assert np.array_equal(got_power, want_power)
        assert np.array_equal(got_ranges, want_ranges)
        assert np.array_equal(got_which, want_which)
        assert got_rates == want_rates


@pytest.mark.parametrize("sonar_name,want_rows", [("popoto_long_range_2row", 2), ("popoto_long_range_3row", 3)])
@pytest.mark.parametrize("combine", ["max", "cfar"])
def test_stacked_rows_sweep_bank_python_and_cpp_engines_agree(sonar_name, want_rows, combine):
    dop_cfg = dict(MAX if combine == "max" else CFAR, batched="on")
    rec = make_ping(sonar_name=sonar_name, target=(-25.0, 350.0, 48.0), velocity=(0.0, -1.1, 0.0), seed=41)
    elev = {"gradient_sigma_per_s": 0.0}
    (py_loop,) = run_reports(dict(CHAIN, engine="python", elevation=elev, doppler=dict(dop_cfg, batched="off")), [rec])
    (py_bat,) = run_reports(dict(CHAIN, engine="python", elevation=elev, doppler=dop_cfg), [rec])
    (cpp_bat,) = run_reports(dict(CHAIN, engine="cpp", elevation=elev, doppler=dop_cfg), [rec])
    assert py_bat["rows"] == cpp_bat["rows"] == want_rows
    same_detections(py_loop, py_bat)
    same_detections(py_bat, cpp_bat)


def test_stacked_rows_batched_sweep_bank_handles_dropped_dead_channels():
    """When dead_channels removes elements from one row, row channel indices are non-uniform in size and packed cleanly."""
    rec = make_ping(sonar_name="popoto_long_range_2row", target=(0.0, 360.0, 50.0), velocity=(0.0, 1.1, 0.0), seed=52)
    base_cfg = dict(CHAIN, engine="cpp", elevation={"gradient_sigma_per_s": 0.0}, dead_channels=[3, 35])
    (want,) = run_reports(dict(base_cfg, doppler=dict(CFAR, batched="off")), [rec])
    (got,) = run_reports(dict(base_cfg, doppler=dict(CFAR, batched="on", batch=2)), [rec])
    assert json.dumps(got, sort_keys=True) == json.dumps(want, sort_keys=True)


# --- (d) CUDA device filter cache, multi-row device bank, and zero-reupload resident detector --------------------------

@needs_cuda
@pytest.mark.parametrize("sonar_name", ["popoto_long_range", "popoto_long_range_2row", "popoto_long_range_3row"])
@pytest.mark.parametrize("combine", ["max", "cfar"])
@pytest.mark.parametrize("with_blanking", [False, True])
def test_cuda_sweep_bank_caches_device_filters_and_hands_resident_map_to_detector(sonar_name, combine, with_blanking):
    dop_cfg = MAX if combine == "max" else CFAR
    recs = [make_ping(sonar_name=sonar_name, window=(720.0, 1060.0), target=(20.0, 900.0, 48.0), velocity=(0.0, 1.1, 0.0),
                      seed=60 + s, sequence=s)
            for s in range(2)]
    extra = {"elevation": {"gradient_sigma_per_s": 0.0}} if sonar_name != "popoto_long_range" else {}
    if with_blanking:
        extra["blanking"] = {"recovery_s": 0.04, "mode": "ignore"}

    host_reps = run_reports(dict(CHAIN, engine="cpp", doppler=dop_cfg, **extra), recs)
    core.clear_doppler_filter_cache()
    core.doppler_profile(reset=True)
    dev_cpp = run_reports(dict(CHAIN, engine="cpp", backend="cuda", doppler=dop_cfg, **extra), recs)
    prof = core.doppler_profile(reset=True)
    assert prof["batched_calls"] == 2
    assert prof["filter_misses"] == 1 and prof["filter_hits"] == 1
    assert prof["device_filter_misses"] == 1 and prof["device_filter_hits"] == 1
    assert prof["detector_resident_calls"] == 2

    dev_py = run_reports(dict(CHAIN, engine="python", backend="cuda", doppler=dop_cfg, **extra), recs)
    for h, dc, dp in zip(host_reps, dev_cpp, dev_py):
        same_detections(h, dc)
        same_detections(dc, dp)
