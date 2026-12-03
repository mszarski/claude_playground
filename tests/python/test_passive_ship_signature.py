"""Parametric merchant/patrol ship passive signature (`ship_signature`) and C++20/OpenMP
streaming passive synthesis (`libs/sim/src/passive_stream.cpp`, `gpusonar/sim/sources.py`).

Tests:
1. Wales & Heitmeyer (2002) ensemble cavitation spectrum values & asymptotic slope, Ross (1976) /
   Urick (1983) +18.06 dB speed-doubling law (60 log10 2) and +6.02 dB length-doubling law, and
   power-preserving DEMON propeller blade-passage envelope normalization.
2. C++20/OpenMP vs NumPy streaming synthesis parity (< 1e-5 relative RMS) across real passband
   and complex baseband records, moving-source Doppler, multipath reflections, directional
   elements, board clock offsets/drifts, and all streaming signal types (`ship_signature`,
   `noise`, `tonals`, `file`).
3. Multi-ping phase continuity of machinery harmonics and DEMON modulation envelope, plus
   96-channel C++ speedup verification over NumPy.
4. End-to-end passive SBL/conventional DOA + DEMON + Goertzel recovery on the 96-channel
   `popoto_passive_moving_ships` scenario (`popoto_face_3x32`).
"""

from __future__ import annotations

import json
import time

import numpy as np
import pytest
from scipy.signal import welch

import gpusonar as gs
from gpusonar import elevation, tonal
from gpusonar.sim import Scene, engine, make_pose, make_provider, run_scenario, simulate_ping
from gpusonar.sim import sources as src
from gpusonar.sonar import SonarModel

core = gs.core
C = 1500.0
ENV = {"sound_speed": C, "temperature": 12.0, "salinity": 35.0}
needs_cpp = pytest.mark.skipif(not engine.HAVE_CPP, reason="needs the C++ simulator in the extension module")


def _flank_sonar(kind: str = "real", fs: float = 32000.0, seconds: float = 1.0, count: int = 8,
                 directional: bool = False, clocks: bool = False) -> SonarModel:
    array_cfg: dict = {"count": count, "pitch": 0.094}
    if directional:
        array_cfg.update(boresight=[0.0, 1.0, 0.0], beamwidth_az=0.8, beamwidth_el=0.9)
    rx_cfg: dict = {"kind": kind, "sample_rate": fs, "window": {"range": [0.0, 0.5 * C * max(seconds - 0.01, 0.01)]}}
    if clocks:
        half = count // 2
        rx_cfg["boards"] = [
            {"first": 0, "count": half},
            {"first": half, "count": count - half, "clock_offset": 1.5e-4, "clock_drift_ppm": 35.0},
        ]
    return SonarModel.load(
        "flank_32",
        {
            "array": array_cfg,
            "transmit": {"waveform": {"type": "cw", "f_start": 5000.0, "f_stop": 5000.0,
                                      "duration": 0.01, "window_alpha": 0.0, "source_level_db_rms": 190.0}},
            "receive": rx_cfg,
        },
    )


def _tone_fit(x: np.ndarray, t: np.ndarray, f: float) -> complex:
    e = np.exp(-2j * np.pi * f * t)
    a = np.sum(x * e) / len(t)
    return complex(a if np.iscomplexobj(x) else 2.0 * a)


def _cone_bearing_deg(record, target_pos) -> float:
    rows = elevation.find_rows(record)
    frame = elevation.array_frame(record, rows)
    d = np.asarray(target_pos, dtype=float) - frame.origin
    u = d / np.linalg.norm(d)
    return float(np.degrees(np.arcsin(u @ frame.along)))


# --- 1. Wales-Heitmeyer spectrum, Ross scaling, and DEMON envelope physics -------------------

def test_wales_heitmeyer_spectrum_values_and_asymptotic_slopes():
    """Wales & Heitmeyer (2002) ensemble equation values and high-frequency -17.6 dB/decade slope."""
    for f in (30.0, 100.0, 340.0, 1000.0, 5000.0, 20000.0, 50000.0):
        want = 230.0 - 10.0 * np.log10(f ** 3.594) + 10.0 * np.log10((1.0 + (f / 340.0) ** 2) ** 0.917)
        got = src.wales_heitmeyer_spectrum_db(f)
        assert isinstance(got, float)
        assert got == pytest.approx(want, abs=1e-11)

    arr = src.wales_heitmeyer_spectrum_db(np.array([100.0, 1000.0, 5000.0]))
    assert arr.shape == (3,)
    assert arr[0] == pytest.approx(158.4503, abs=1e-3)
    assert arr[1] == pytest.approx(131.2084, abs=1e-3)
    assert arr[2] == pytest.approx(118.4892, abs=1e-3)

    # High-frequency asymptotic slope: -35.94 + 2 * 9.17 = -17.60 dB/decade (~ -5.298 dB/octave).
    slope_decade = src.wales_heitmeyer_spectrum_db(50000.0) - src.wales_heitmeyer_spectrum_db(5000.0)
    assert slope_decade == pytest.approx(-17.60, abs=0.02)
    slope_octave = src.wales_heitmeyer_spectrum_db(40000.0) - src.wales_heitmeyer_spectrum_db(20000.0)
    assert slope_octave == pytest.approx(-17.60 * np.log10(2.0), abs=0.01)


def test_ross_speed_doubling_18db_law_and_demon_power_conservation():
    """Ross (1976) / Urick (1983) 60 log10(V/V_ref) + 20 log10(L/L_ref) scaling and Welch PSD check."""
    assert src.ross_cavitation_offset_db(12.0, 100.0, speed_ref_kts=12.0, length_ref_m=100.0) == pytest.approx(0.0, abs=1e-12)
    speed_double_db = (
        src.ross_cavitation_offset_db(24.0, 120.0) - src.ross_cavitation_offset_db(12.0, 120.0)
    )
    assert speed_double_db == pytest.approx(60.0 * np.log10(2.0), abs=1e-12)
    assert speed_double_db == pytest.approx(18.0618, abs=1e-4)

    len_double_db = (
        src.ross_cavitation_offset_db(12.0, 200.0) - src.ross_cavitation_offset_db(12.0, 100.0)
    )
    assert len_double_db == pytest.approx(20.0 * np.log10(2.0), abs=1e-12)

    # DEMON envelope is non-negative and unit-RMS over full revolutions.
    u = np.linspace(0.0, 10.0, 20000, endpoint=False)
    env = src.propeller_demon_envelope(
        u, shaft_hz=2.0, n_blades=4, demon_depth=0.6, demon_harmonics=(1.0, 0.5),
        shaft_asymmetry=0.35, shaft_phase=0.4, harmonic_phases=(1.1, 2.3),
    )
    assert np.all(env >= 0.0)
    assert float(np.sqrt(np.mean(env ** 2))) == pytest.approx(1.0, rel=1e-4)

    # Hydrophone Welch PSD of simulated ship_signature obeys Wales-Heitmeyer + Ross (+18.06 dB for 2x speed)
    # and preserves broadband power when DEMON modulation is enabled.
    model = _flank_sonar("real", fs=32000.0, seconds=4.0, count=1)
    r = 250.0
    rx_cfg = model.config["receive"]
    sens = float(rx_cfg.get("sensitivity_db") or 0.0) + float(rx_cfg.get("gain_db", 0.0))

    def measure_psd(speed_kts: float, demon_depth: float, shaft_asymmetry: float, seed: int = 12):
        item = [{
            "origin": [0.0, r, 0.0],
            "signal": {
                "type": "ship_signature",
                "speed_kts": speed_kts,
                "length_m": 100.0,
                "shaft_rpm": 120.0,
                "n_blades": 4,
                "demon_depth": demon_depth,
                "shaft_asymmetry": shaft_asymmetry,
                "cavitation_band": [500.0, 14000.0],
            },
        }]
        rec = simulate_ping(
            model, make_pose(), Scene(), environment=ENV, absorption_model="none", adc=False,
            sources=src.build_sources(item, np.random.default_rng(seed)), transmit=False,
            rng=np.random.default_rng(seed),
        )
        f, pxx = welch(rec.samples.array[0], fs=32000.0, nperseg=1024)
        return f, pxx

    f, p12 = measure_psd(12.0, demon_depth=0.35, shaft_asymmetry=0.12)
    _, p24 = measure_psd(24.0, demon_depth=0.35, shaft_asymmetry=0.12)
    _, p12_unmod = measure_psd(12.0, demon_depth=0.0, shaft_asymmetry=0.0)

    band = (f >= 1000.0) & (f <= 12000.0)
    want_12 = src.wales_heitmeyer_spectrum_db(f[band]) - 20.0 * np.log10(r) + sens
    assert np.mean(10.0 * np.log10(p12[band]) - want_12) == pytest.approx(0.0, abs=0.35)
    assert np.mean(10.0 * np.log10(p24[band] / p12[band])) == pytest.approx(60.0 * np.log10(2.0), abs=0.15)
    # DEMON envelope normalization keeps total radiated broadband power unchanged.
    assert 10.0 * np.log10(np.mean(p12[band]) / np.mean(p12_unmod[band])) == pytest.approx(0.0, abs=0.15)

    with pytest.raises(ValueError, match="unknown keys"):
        src.build_sources([{"origin": [0, 100, 0], "signal": {"type": "ship_signature", "bogus": 1.0}}])


# --- 2. C++20/OpenMP vs NumPy parity (< 1e-5 relative RMS) ----------------------------------

@needs_cpp
@pytest.mark.parametrize("kind,fs", [("real", 32000.0), ("baseband", 8000.0)])
def test_cpp_vs_numpy_parity_ship_signature_moving_multipath_and_clocks(kind: str, fs: float, tmp_path):
    """Exact C++ vs NumPy parity (< 1e-5 relative RMS) on moving ship_signature, noise, tonals, and file."""
    model = _flank_sonar(kind=kind, fs=fs, seconds=0.6, count=8, directional=True, clocks=True)
    # Image-source with a fast sand bottom gives complex reflection amplitudes beyond critical angle (exercises analytic_tones).
    provider_cpp = make_provider(
        "image_source", C,
        {"surface_z": 0.0, "bottom_z": 90.0, "max_order": 1,
         "bottom": {"speed": 1750.0, "density": 1.9, "attenuation": 0.5}},
        engine="cpp",
    )
    provider_np = make_provider(
        "image_source", C,
        {"surface_z": 0.0, "bottom_z": 90.0, "max_order": 1,
         "bottom": {"speed": 1750.0, "density": 1.9, "attenuation": 0.5}},
        engine="numpy",
    )

    burst_rate = 32000.0
    m_idx = np.arange(int(0.8 * burst_rate))
    burst = np.cos(2.0 * np.pi * 4800.0 * m_idx / burst_rate) * np.hanning(len(m_idx))
    burst_path = tmp_path / "file_src.npy"
    np.save(burst_path, burst)

    items = [
        {
            "label": "moving_ship",
            "origin": [-120.0, 380.0, 8.0],
            "velocity": [9.5, -11.0, 0.0],
            "signal": {
                "type": "ship_signature",
                "speed_kts": 16.0,
                "length_m": 135.0,
                "shaft_rpm": 135.0,
                "n_blades": 5,
                "demon_depth": 0.4,
                "demon_harmonics": [1.0, 0.35],
                "shaft_asymmetry": 0.15,
                "cavitation_band": [300.0, 15000.0],
                "machinery": {
                    "fundamental_hz": 1150.0,
                    "harmonics_db": [135.0, None, None, 146.0],
                },
            },
        },
        {
            "label": "aux_tonal",
            "origin": [90.0, 420.0, 25.0],
            "velocity": [-6.0, -4.0, 0.2],
            "signal": {"type": "tonals", "lines": [{"frequency": 5350.0, "level_db": 148.0, "phase_deg": 35.0}]},
        },
        {
            "label": "broad_noise",
            "origin": [40.0, 310.0, 18.0],
            "velocity": [3.0, -5.0, 0.0],
            "signal": {"type": "noise", "level_db": 122.0, "slope_db_per_octave": -4.0, "reference_frequency": 5000.0},
        },
        {
            "label": "file_ping",
            "origin": [-50.0, 260.0, 15.0],
            "velocity": [4.0, 2.0, 0.0],
            "signal": {"type": "file", "path": str(burst_path), "sample_rate": burst_rate, "level_db": 152.0, "start": 0.0},
        },
    ]

    pose = make_pose(position=(0.0, 0.0, 35.0), velocity=(2.5, -0.5, 0.0))
    rec_cpp = simulate_ping(
        model, pose, Scene(), environment=ENV, provider=provider_cpp, absorption_model="francois_garrison",
        adc=False, sources=src.build_sources(items, np.random.default_rng(7)), transmit=False,
        rng=np.random.default_rng(19), scenario_time=3.5, engine="cpp",
    )
    rec_np = simulate_ping(
        model, pose, Scene(), environment=ENV, provider=provider_np, absorption_model="francois_garrison",
        adc=False, sources=src.build_sources(items, np.random.default_rng(7)), transmit=False,
        rng=np.random.default_rng(19), scenario_time=3.5, engine="numpy",
    )

    a = rec_cpp.samples.array.astype(np.complex128 if kind == "baseband" else np.float64)
    b = rec_np.samples.array.astype(np.complex128 if kind == "baseband" else np.float64)
    rms_ref = float(np.sqrt(np.mean(np.abs(b) ** 2)))
    rel_rms = float(np.sqrt(np.mean(np.abs(a - b) ** 2))) / rms_ref
    assert rms_ref > 0.0
    assert rel_rms < 1e-5, (kind, rel_rms)


# --- 3. Multi-ping phase continuity & 96-channel C++ speedup ---------------------------------

def test_multi_ping_phase_continuity_of_ship_machinery_and_demon_envelope():
    """Machinery harmonics and DEMON propeller modulation maintain continuous phase across pings."""
    model = _flank_sonar("real", fs=32000.0, seconds=0.5, count=1)
    r = 120.0
    sources = src.build_sources(
        [{
            "label": "ship",
            "origin": [0.0, r, 0.0],
            "signal": {
                "type": "ship_signature",
                "speed_kts": 12.0,
                "length_m": 120.0,
                "shaft_rpm": 150.0,
                "n_blades": 5,
                "demon_depth": 0.4,
                "cavitation_band": [200.0, 2000.0],   # keep cavitation below the 5.5 kHz machinery tone
                "machinery": {"fundamental_hz": 1100.0, "harmonics_db": [None, None, None, None, 160.0]},
            },
        }],
        np.random.default_rng(42),
    )

    phases = []
    for t0 in (0.0, 0.8, 1.9):
        rec = simulate_ping(
            model, make_pose(), Scene(), environment=ENV, absorption_model="none", adc=False,
            sources=sources, transmit=False, rng=np.random.default_rng(100 + int(t0 * 10)), scenario_time=t0,
        )
        s = rec.samples
        t = t0 + s.start_time + np.arange(s.n_samples) / s.sample_rate - r / C
        phases.append(np.angle(_tone_fit(s.array[0].astype(float), t, 5500.0)))
    assert np.angle(np.exp(1j * (phases[1] - phases[0]))) == pytest.approx(0.0, abs=1e-3)
    assert np.angle(np.exp(1j * (phases[2] - phases[0]))) == pytest.approx(0.0, abs=1e-3)

    # DEMON envelope continuity across adjacent 4.0 s ping windows.
    sig = sources[0].signals[0]
    psi0, psi_h = sig["_demon_phases"]
    dt = 1.0 / 1000.0
    u_ping0 = np.arange(0.0, 4.0, dt)
    u_ping1 = np.arange(4.0, 8.0, dt)
    e0 = src.propeller_demon_envelope(u_ping0, 2.5, 5, demon_depth=0.4, shaft_phase=psi0, harmonic_phases=psi_h)
    e1 = src.propeller_demon_envelope(u_ping1, 2.5, 5, demon_depth=0.4, shaft_phase=psi0, harmonic_phases=psi_h)
    e_whole = src.propeller_demon_envelope(
        np.concatenate([u_ping0, u_ping1]), 2.5, 5, demon_depth=0.4, shaft_phase=psi0, harmonic_phases=psi_h
    )
    assert np.allclose(np.concatenate([e0, e1]), e_whole, rtol=0.0, atol=1e-13)


@needs_cpp
def test_96_channel_cpp_speedup_and_parity():
    """On 96 channels (`popoto_long_range_3row`), C++ passive_stream matches NumPy (< 1e-5) and is faster."""
    model = SonarModel.load(
        "popoto_long_range_3row",
        {"receive": {"kind": "baseband", "sample_rate": 8000.0, "window": {"range": [0.0, 0.0]}}},
    )
    assert len(model.positions) == 96
    provider_cpp = make_provider("image_source", C, {"surface_z": 0.0, "bottom_z": None, "max_order": 1}, engine="cpp")
    provider_np = make_provider("image_source", C, {"surface_z": 0.0, "bottom_z": None, "max_order": 1}, engine="numpy")
    item = [{
        "origin": [-900.0, 2800.0, 6.0],
        "velocity": [5.0, -7.0, 0.0],
        "signal": {
            "type": "ship_signature",
            "speed_kts": 15.0,
            "length_m": 130.0,
            "shaft_rpm": 120.0,
            "n_blades": 4,
            "machinery": {"fundamental_hz": 1100.0, "harmonics_db": [None, None, None, 140.0]},
        },
    }]
    pose = make_pose(position=(0.0, 0.0, 80.0), velocity=(1.5, 0.0, 0.0))

    # Warm-up call so Kaiser table / module dispatch are warm.
    _ = simulate_ping(
        model, pose, Scene(), environment=ENV, provider=provider_cpp, absorption_model="none", adc=False,
        sources=src.build_sources(item, np.random.default_rng(3)), transmit=False,
        rng=np.random.default_rng(9), engine="cpp",
    )

    t0 = time.perf_counter()
    rec_cpp = simulate_ping(
        model, pose, Scene(), environment=ENV, provider=provider_cpp, absorption_model="francois_garrison", adc=False,
        sources=src.build_sources(item, np.random.default_rng(5)), transmit=False,
        rng=np.random.default_rng(11), engine="cpp",
    )
    dt_cpp = time.perf_counter() - t0

    t1 = time.perf_counter()
    rec_np = simulate_ping(
        model, pose, Scene(), environment=ENV, provider=provider_np, absorption_model="francois_garrison", adc=False,
        sources=src.build_sources(item, np.random.default_rng(5)), transmit=False,
        rng=np.random.default_rng(11), engine="numpy",
    )
    dt_np = time.perf_counter() - t1

    a = rec_cpp.samples.array.astype(np.complex128)
    b = rec_np.samples.array.astype(np.complex128)
    rel_rms = float(np.sqrt(np.mean(np.abs(a - b) ** 2)) / np.sqrt(np.mean(np.abs(b) ** 2)))
    assert rel_rms < 1e-5
    assert dt_cpp < dt_np, (dt_cpp, dt_np)


# --- 4. End-to-end passive DOA + DEMON + Goertzel recovery on popoto_passive_moving_ships -----

def test_end_to_end_popoto_passive_moving_ships_doa_demon_and_goertzel():
    """Run `popoto_passive_moving_ships` and recover both moving vessels' bearings (< 1.5 deg),
    true shaft rates, blade counts / blade-pass frequencies (> 10 dB SNR), and Doppler-shifted
    machinery harmonics via SBL/conventional DOA + DEMON + Goertzel (`libs/live` C++ & Python).
    """
    result = run_scenario("popoto_passive_moving_ships")
    records = result.records
    assert len(records) == 4
    assert records[0].samples.n_channels == 96
    assert records[0].samples.n_samples == 32000

    cfg_sources = result.config["sources"]
    plat_pos0 = np.asarray(result.config["platform"]["position"], dtype=float)
    plat_vel = np.asarray(result.config["platform"]["velocity"], dtype=float)
    c_env = float(records[0].environment.sound_speed)

    # True bearings and Doppler-shifted rates at the middle of the 16 s capture (t_mid = 8.0 s).
    t_mid = 8.0
    mid_rec = records[2]   # starts at t = 8.0 s
    ships = []
    for item in cfg_sources:
        p0 = np.asarray(item["origin"], dtype=float)
        vs = np.asarray(item["velocity"], dtype=float)
        p_mid = p0 + vs * t_mid
        rx_mid = plat_pos0 + plat_vel * t_mid
        bearing_true = _cone_bearing_deg(mid_rec, p_mid)
        # Direction from source to receiver for TR 0702 eq. 63 Doppler factor.
        dfac = src.doppler_factor(vs, plat_vel, rx_mid - p_mid, c_env)
        sig = item["signal"]
        f_shaft_true = (float(sig["shaft_rpm"]) / 60.0) * dfac
        n_blades = int(sig["n_blades"])
        f_blade_true = n_blades * f_shaft_true
        f_mach_emit = float(sig["machinery"]["fundamental_hz"]) * 4.0
        f_mach_true = f_mach_emit * dfac
        ships.append({
            "label": item["label"],
            "bearing_deg": bearing_true,
            "shaft_hz": f_shaft_true,
            "blades": n_blades,
            "blade_hz": f_blade_true,
            "mach_emit_hz": f_mach_emit,
            "mach_recv_hz": f_mach_true,
        })
    ships.sort(key=lambda d: d["bearing_deg"])

    # 4a. Passive wideband DOA (`core.doa_passive` with both SBL and conventional beamforming).
    for method in ("sbl", "conventional"):
        frames, _ = core.doa_passive(
            mid_rec, 4000.0, 6000.0, n_fft=256, hop=128, n_average=16,
            first_deg=-60.0, last_deg=60.0, step_deg=0.5, method=method,
            max_sources=2, min_snr_db=3.0,
        )
        assert len(frames) >= 6
        peak_sets = [sorted(np.degrees(pk[0]) for pk in fr["peaks"]) for fr in frames if len(fr["peaks"]) >= 2]
        assert len(peak_sets) >= len(frames) - 1
        mean_bearings = np.mean(peak_sets, axis=0)
        for got_b, want in zip(mean_bearings, ships):
            assert got_b == pytest.approx(want["bearing_deg"], abs=1.5), (method, got_b, want)

    # 4b. DEMON + Goertzel through both C++ (`TonalAnalyzerCpp`) and Python (`tonal.passive_report`).
    tonal_cfg = {
        "bearings_deg": [-50.0, 50.0, 1.0],
        "goertzel": {
            "lines": [4400.0, 4800.0],
            "block_s": 1.0,
            "search_bins": 40,
            "min_snr_db": 10.0,
        },
        "demon": {
            "band": [4000.0, 6000.0],
            "segment_s": 4.0,
            "segment_overlap": 0.5,
            "min_segments": 4,
            "n_average": 8,
            "gram": True,
        },
    }

    cpp_analyzer = core.TonalAnalyzerCpp(tonal.cpp_options(tonal_cfg, 4000.0, 6000.0))
    cpp_events = [ev for r in records for ev in json.loads(cpp_analyzer.push(r))]
    py_analyzer = tonal.TonalAnalyzer(tonal_cfg, 4000.0, 6000.0)
    py_events = [ev for r in records for ev in py_analyzer.push(r)]

    for tag, events in (("cpp", cpp_events), ("python", py_events)):
        demon_events = [e for e in events if e["kind"] == "demon"]
        assert len(demon_events) >= 3, tag
        last_demon = demon_events[-1]
        detected_sources = sorted(
            (s for s in last_demon["sources"] if s["shaft_hz"] is not None and s["blades"] is not None),
            key=lambda s: s["bearing_deg"],
        )
        assert len(detected_sources) == 2, (tag, last_demon["sources"])
        for got_src, want in zip(detected_sources, ships):
            assert got_src["bearing_deg"] == pytest.approx(want["bearing_deg"], abs=1.5), tag
            assert got_src["blades"] == want["blades"], tag
            assert got_src["shaft_hz"] == pytest.approx(want["shaft_hz"], abs=0.05), tag
            assert got_src["blade_hz"] == pytest.approx(want["blade_hz"], abs=0.15), tag
            by_harm = {line["harmonic"]: line for line in got_src["lines"]}
            assert 1 in by_harm and want["blades"] in by_harm, (tag, by_harm)
            assert by_harm[want["blades"]]["snr_db"] > 10.0, tag
            assert by_harm[1]["snr_db"] > 10.0, tag

        # Goertzel machinery harmonic recovery (Doppler-shifted frequencies and bearings).
        goertzel_events = [e for e in events if e["kind"] == "goertzel"]
        assert len(goertzel_events) == 16, tag
        mid_goertzel = goertzel_events[8]["lines"]
        for line, want in zip(mid_goertzel, ships):
            assert line["detected"], (tag, line)
            assert line["snr_db"] > 10.0, (tag, line)
            assert line["bearing_deg"] == pytest.approx(want["bearing_deg"], abs=1.5), (tag, line)
            assert line["frequency_hz"] == pytest.approx(want["mach_recv_hz"], abs=0.35), (tag, line)
            assert line["frequency_hz"] - want["mach_emit_hz"] > 15.0, (tag, line)

    # Full integrated passive_report attaches tonal results to SBL passive DOA peaks.
    passive_cfg = {
        "f_low": 4000.0, "f_high": 6000.0, "n_fft": 256, "hop": 256, "n_average": 32,
        "first_deg": -50.0, "last_deg": 50.0, "step_deg": 0.5, "method": "sbl",
        "max_sources": 2, "min_snr_db": 3.0, "tonal": tonal_cfg,
    }
    report_cpp = tonal.passive_report(records, passive_cfg, engine="cpp")
    with_demon = [frame for frame in report_cpp if "tonal" in frame and "demon" in frame["tonal"]]
    assert len(with_demon) >= 3
    attached = with_demon[-1]["tonal"]["demon"][-1]["sources"]
    assert sorted(s["peak"] for s in attached if s["shaft_hz"]) == [0, 1]
