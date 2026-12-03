"""Offline format-faithful calibration and inspection tests for public open sonar datasets.

All fixtures are tiny synthetic files generated locally in `tmp_path` (zero network access,
zero committed dataset binaries). Covers:
1. Synthetic FFI `Watermark BCH1`-style 4-hydrophone `35 kHz` `.mat` impulse response
   (`h[n_snapshots, n_delays, 4]`) -> `open_data_inspect` inspection + active Popoto chirp
   convolution (`synthesize_watermark_ping_records`) -> causal multipath arrival peaks and
   inter-channel delays verified after `recon.prepare`.
2. Synthetic Penn State `AirSAS` (`sound_speed = 343.0` m/s, `10–30 kHz` LFM centered at
   `20 kHz` in air) -> `.h5` inspection + 2-point sub-wavelength SAS focusing via
   `recon.sas_image` + rough-interface `simcal.calibrate_sas_image` compatibility.
3. Synthetic `ShipsEar` / `MBARI` / `DCLDE`-class `52,734 Hz` 4-channel `.wav` -> Nyquist check
   against Popoto's `23 kHz` centre, YAML-1.1 sidecar number hygiene (no malformed `e3` strings),
   `WavSource` loading, and `gpusonar.sim.noise_fit` (`load_recording` + `fit` + `tools/fit_noise.py`).
4. Blueprint Subsea `.oculus` (`0x4f53`) and SoundMetrics `.aris` (`0x00534c46`) binary header
   inspection, documentation completeness, zero references to the distribution-limited report,
   and `--help` exit code `0`.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

import h5py
import numpy as np
import pytest
from scipy.io import savemat, wavfile
import yaml

import gpusonar as gs
from gpusonar import environment, recon, simcal
from gpusonar.sim import channel_replay as cr
from gpusonar.sim import noise_fit as nf
from gpusonar.sim import run_scenario
from gpusonar.sources.wav import WavSource

ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = ROOT / "tools" / "open_data_inspect.py"
DOC_PATH = ROOT / "docs" / "OPEN_DATASETS_FOR_CALIBRATION.md"
HOST = gs.core.Backend.Host

# Same pattern as tests/python/test_yaml_numbers.py: catches unsigned/dotless exponents that
# plain PyYAML 1.1 parses as strings instead of numbers.
NUMBERISH = re.compile(r"^[-+]?(?:\d[\d_]*\.?\d*|\.\d+)[eE][-+]?\d+$|^[-+]?(?:inf|infinity|nan)$", re.IGNORECASE)


def _load_inspect_module():
    spec = importlib.util.spec_from_file_location("open_data_inspect", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _numberish_strings(value, where=""):
    if isinstance(value, dict):
        for k, v in value.items():
            if isinstance(k, str) and NUMBERISH.match(k.strip()):
                yield f"{where}.{k} (key)", k
            yield from _numberish_strings(v, f"{where}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _numberish_strings(v, f"{where}[{i}]")
    elif isinstance(value, str) and NUMBERISH.match(value.strip()):
        yield where, value


# =================================================================================================
# 1. Synthetic Watermark BCH1 4-hydrophone 35 kHz .mat -> Popoto active chirp replay
# =================================================================================================

def test_watermark_bch1_4ch_mat_inspection_and_popoto_chirp_convolution(tmp_path):
    odi = _load_inspect_module()

    # BCH1 parameters: fc = 35 kHz, B = fs_tau = 5 kHz (32.5-37.5 kHz), 4 hydrophones at 3..6 m depth.
    n_snapshots = 32
    n_delays = 96
    n_channels = 4
    fs_tau = 5000.0
    fs_t = 9.8
    fc = 35000.0

    # Distinct causal direct arrival and surface-bounce multipath arrival per hydrophone:
    direct_bins = [12, 15, 18, 21]       # 2.4, 3.0, 3.6, 4.2 ms (0.6 ms inter-channel step)
    multipath_bins = [34, 37, 40, 43]    # +4.4 ms causal multipath arrival on each hydrophone

    h_mat = np.zeros((n_snapshots, n_delays, n_channels), dtype=np.complex128)
    for m in range(n_channels):
        # Band-limited taps so resampling & passband convolution are smooth and alias-free:
        p_dir = cr.band_pulse(n_delays, fs_tau, 0.85 * fs_tau, direct_bins[m] / fs_tau)
        p_mp = cr.band_pulse(n_delays, fs_tau, 0.85 * fs_tau, multipath_bins[m] / fs_tau)
        # Mild slow surface-wave phase modulation on the multipath tap:
        mod = np.exp(1j * 0.25 * np.sin(2.0 * np.pi * 0.4 * np.arange(n_snapshots) / fs_t))
        h_mat[:, :, m] = 1.0 * p_dir[None, :] + (0.45 * mod)[:, None] * p_mp[None, :]

    mat_path = tmp_path / "BCH1_001_4ch.mat"
    savemat(
        str(mat_path),
        {
            "h": h_mat,
            "fc": fc,
            "fs_tau": fs_tau,
            "B": fs_tau,
            "fs_t": fs_t,
            "V0": 0.0,
            "rx_depths_m": np.array([3.0, 4.0, 5.0, 6.0]),
        },
    )

    summary = odi.inspect_path(mat_path)
    assert summary["kind"] == "watermark_mat"
    assert summary["n_channels"] == 4
    assert summary["n_snapshots"] == n_snapshots and summary["n_delays"] == n_delays
    assert summary["fc_hz"] == pytest.approx(35000.0)
    assert summary["band_hz"] == pytest.approx([32500.0, 37500.0])
    assert summary["overlaps_popoto_18_38khz"] is True
    assert summary["strongest_arrival_delay_ms"] == pytest.approx([b / fs_tau * 1.0e3 for b in direct_bins], abs=0.25)

    # Convolve a Popoto 33-37 kHz LFM chirp with the 4-channel Watermark h(t, tau):
    records = odi.synthesize_watermark_ping_records(
        mat_path,
        n_channels=4,
        waveform_type="lfm",
        f_start_hz=33000.0,
        f_stop_hz=37000.0,
        pulse_duration_s=0.025,
        sample_rate_hz=100000.0,
        ping_times_s=[0.2, 1.0],
        noise_rms=1.0e-4,
        water_depth_m=20.0,
        seed=7,
    )
    assert len(records) == 2
    for rec in records:
        rep = gs.core.validate(rec)
        assert rep.ok, f"PingRecord validation errors: {[(e.field, e.message) for e in rep.issues]}"
        assert rec.samples.n_channels == 4

    # Pulse-compress and verify causal direct + multipath arrival peaks and inter-channel delays:
    recon.prepare(records, compress=True, backend=HOST)
    comp = records[0]
    fs_bb = comp.samples.sample_rate
    t0 = comp.samples.start_time
    env = np.abs(comp.samples.array)

    measured_direct_s = []
    for m in range(4):
        peaks = cr.find_arrivals(env[m] ** 2, n=2, min_separation=int(0.002 * fs_bb), threshold_db=-15.0)
        assert len(peaks) == 2, f"expected 2 causal arrivals on channel {m}, got {peaks}"
        t_peaks = sorted(t0 + p / fs_bb for p in peaks)
        want_dir = direct_bins[m] / fs_tau
        want_mp = multipath_bins[m] / fs_tau
        assert t_peaks[0] == pytest.approx(want_dir, abs=0.35e-3)
        assert t_peaks[1] == pytest.approx(want_mp, abs=0.35e-3)
        assert t_peaks[1] > t_peaks[0] > 0.0
        # Direct arrival stronger than secondary bounce:
        i_dir = int(round((want_dir - t0) * fs_bb))
        i_mp = int(round((want_mp - t0) * fs_bb))
        win = max(2, int(round(0.0005 * fs_bb)))
        amp_dir = env[m, max(0, i_dir - win):i_dir + win + 1].max()
        amp_mp = env[m, max(0, i_mp - win):i_mp + win + 1].max()
        assert amp_mp / amp_dir == pytest.approx(0.45, abs=0.08)
        measured_direct_s.append(t_peaks[0])

    # Inter-channel delays across the 4 hydrophones match 0.6 ms per channel step:
    inter_channel_dt = np.diff(measured_direct_s)
    assert np.allclose(inter_channel_dt, 3.0 / fs_tau, atol=0.25e-3)


# =================================================================================================
# 2. Synthetic Penn State AirSAS (c = 343.0 m/s, 20 kHz LFM in air) -> focusing & calibrate_sas_image
# =================================================================================================

def test_airsas_in_air_inspection_subwavelength_focusing_and_sas_calibration(tmp_path):
    odi = _load_inspect_module()

    # 2a. Inspect a synthetic AirSAS-style HDF5 scene file:
    airsas_h5 = tmp_path / "pf_sphere_01.h5"
    with h5py.File(airsas_h5, "w") as f:
        non_ac = f.create_group("non_acoustic")
        non_ac.create_dataset("sound_speed", data=np.float64(343.0))
        non_ac.create_dataset("temperature", data=np.float64(20.0))
        non_ac.create_dataset("fs", data=np.float64(100000.0))
        non_ac.create_dataset("fc", data=np.float64(20000.0))
        non_ac.create_dataset("rx_coords", data=np.zeros((4, 3), dtype=np.float64))
        for ch_idx in range(4):
            g = f.create_group(f"rx_{ch_idx}")
            g.create_dataset("time_series", data=np.zeros((32, 256), dtype=np.float32))

    h5_info = odi.inspect_path(airsas_h5)
    assert h5_info["kind"] == "airsas_h5"
    assert h5_info["medium"] == "air"
    assert h5_info["sound_speed_m_s"] == pytest.approx(343.0)
    assert h5_info["n_elements"] == 4
    assert h5_info["wavelength_m"] == pytest.approx(343.0 / 20000.0)

    # 2b. Simulate 2 point targets in air (c = 343.0 m/s, 10-30 kHz LFM, lambda = 1.715 cm):
    c_air = 343.0
    fc_air = 20000.0
    wavelength_m = c_air / fc_air
    env_air = environment.resolve({"sound_speed": c_air}, strict=False)
    sonar_air_overrides = {
        "name": "airsas_4ch",
        "nominal_sound_speed": c_air,
        "array": {
            "layout": "uniform_line",
            "count": 4,
            "pitch": 0.0085,
            "axis": [1.0, 0.0, 0.0],
            "boresight": [0.0, 1.0, 0.0],
            "element_width": 0.0085,
            "element_height": 0.0085,
        },
        "transmit": {
            "kind": "point",
            "lever_arm": [0.0, 0.0, 0.0],
            "boresight": [0.0, 1.0, 0.0],
            "aperture_width": 0.0191,
            "aperture_height": 0.0191,
            "waveform": {
                "type": "lfm",
                "f_start": 10.0e+3,
                "f_stop": 30.0e+3,
                "duration": 1.0e-3,
                "window_alpha": 0.1,
                "source_level_db_rms": None,
                "amplitude": 1.0,
            },
        },
        "receive": {
            "kind": "real",
            "sample_rate": 100.0e+3,
            "adc_bits": 16,
            "adc_full_scale": 1.0,
            "sensitivity_db": None,
            "gain_db": 0.0,
            "window": {"range": [1.2, 2.5]},
        },
    }

    target_a = [-0.08, 1.80, 0.0]
    target_b = [0.08, 1.85, 0.0]
    point_cfg = {
        "name": "airsas_points",
        "fidelity": "free_field",
        "sonar": "sas_minsas120",
        "sonar_overrides": sonar_air_overrides,
        "environment": env_air,
        "platform": {
            "speed": 0.17,
            "legs": [{"start": [-0.85, 0.0, 0.0], "heading_deg": 0.0, "pings": 101}],
        },
        "pings": {"interval": 0.1},
        "scene": [{"type": "points", "positions": [target_a, target_b], "amplitude": 1.0}],
        "receiver": {"noise_rms": 0.0, "adc": False},
        "seed": 0,
    }
    point_records = run_scenario(point_cfg, backend=HOST).records
    assert point_records[0].environment.sound_speed == pytest.approx(343.0)

    px = 0.002
    x = np.arange(-0.18, 0.18, px)
    y = np.arange(1.70, 1.95, px)
    X, Y = np.meshgrid(x, y, indexing="ij")
    pts = np.stack([X, Y, np.zeros_like(X)], axis=-1)
    slc = recon.sas_image(point_records, pts, interp="sinc", backend=HOST)
    mag = np.abs(slc)

    half = len(x) // 2
    ia = np.unravel_index(int(np.argmax(mag[:half])), mag[:half].shape)
    ib = np.unravel_index(int(np.argmax(mag[half:])), mag[half:].shape)
    assert x[ia[0]] == pytest.approx(target_a[0], abs=0.0025)
    assert y[ia[1]] == pytest.approx(target_a[1], abs=0.0025)
    assert x[half + ib[0]] == pytest.approx(target_b[0], abs=0.0025)
    assert y[ib[1]] == pytest.approx(target_b[1], abs=0.0025)

    # Sub-wavelength -3 dB FWHM in both along-track and cross-track (< lambda = 1.715 cm):
    peak_a = mag[ia[0], ia[1]]
    fwhm_along_m = int(np.sum(mag[:half, ia[1]] >= peak_a / np.sqrt(2.0))) * px
    fwhm_range_m = int(np.sum(mag[ia[0], :] >= peak_a / np.sqrt(2.0))) * px
    assert 0.004 <= fwhm_along_m < wavelength_m
    assert 0.004 <= fwhm_range_m < wavelength_m

    # 2c. Rough interface + proud block shadow in air -> `simcal.calibrate_sas_image` compatibility:
    speckle_overrides = {
        **sonar_air_overrides,
        "receive": {
            "kind": "baseband",
            "sample_rate": 40.0e+3,
            "adc_bits": 16,
            "adc_full_scale": 1.0,
            "sensitivity_db": None,
            "gain_db": 0.0,
            "window": {"range": [1.3, 2.6]},
        },
    }
    speckle_cfg = {
        "name": "airsas_rough_interface",
        "fidelity": "free_field",
        "sonar": "sas_minsas120",
        "sonar_overrides": speckle_overrides,
        "environment": env_air,
        "platform": {
            "speed": 0.17,
            "legs": [{"start": [-0.55, 0.0, -0.4], "heading_deg": 0.0, "pings": 65}],
        },
        "pings": {"interval": 0.1},
        "scene": [
            {
                "type": "seafloor",
                "label": "rough_interface",
                "x_range": [-0.28, 0.28],
                "y_range": [1.60, 2.15],
                "density": 28000.0,
                "lambert_mu_db": -20.0,
            },
            {
                "type": "box",
                "label": "proud_block",
                "min": [-0.05, 1.78, -0.09],
                "max": [0.05, 1.86, 0.0],
                "density": 28000.0,
                "mu_db": -6.0,
            },
        ],
        "receiver": {"noise_rms": 0.0, "adc": False},
        "seed": 19,
    }
    speckle_records = run_scenario(speckle_cfg, backend=HOST).records
    px_tile = 0.004
    xs = np.arange(-0.22, 0.22, px_tile)
    ys = np.arange(1.64, 2.12, px_tile)
    Xs, Ys = np.meshgrid(xs, ys, indexing="ij")
    intensity = np.abs(
        recon.sas_image(speckle_records, np.stack([Xs, Ys, np.zeros_like(Xs)], axis=-1), interp="linear", backend=HOST)
    ) ** 2

    cal = simcal.calibrate_sas_image(intensity, px_tile, block=20)
    assert 0.85 <= cal.scintillation_index <= 1.75
    assert 3.0e-5 < cal.cell_area_m2 < 4.0e-4        # ~1 cm x 1 cm resolution cell (~1e-4 m^2)
    assert cal.density_per_m2 > 5000.0
    assert cal.shadow_below_seabed_db < -5.0
    over = cal.overrides(seafloor_label="rough_interface", max_density=25000.0)
    assert over["seafloor"]["density"] <= 25000.0


# =================================================================================================
# 3. Synthetic ShipsEar / MBARI 52.7 kHz 4-channel .wav -> sidecar YAML & noise_fit
# =================================================================================================

def test_shipsear_mbari_52k7_4ch_wav_sidecar_and_noise_fit(tmp_path, capsys):
    odi = _load_inspect_module()

    fs = 52734  # ShipsEar exact sample rate (Nyquist = 26,367 Hz > Popoto 23 kHz centre)
    duration_s = 1.6
    n_samples = int(round(fs * duration_s))
    rng = np.random.default_rng(42)

    # Spatially correlated colored vessel/ambient noise + 120 Hz harmonic tonal across 4 hydrophones:
    common = rng.standard_normal(n_samples)
    common = np.convolve(common, np.array([0.25, 0.5, 0.25]), mode="same")
    t = np.arange(n_samples) / fs
    tonal = 0.08 * np.sin(2.0 * np.pi * 620.0 * t)
    chans = []
    for m in range(4):
        shift = m * 2
        sig = 0.6 * np.roll(common, shift) + 0.4 * rng.standard_normal(n_samples) + tonal
        chans.append(sig)
    audio_f = np.stack(chans, axis=1)  # [samples, channels] for scipy.io.wavfile.write
    audio_i16 = np.clip(audio_f / (4.0 * np.std(audio_f)) * 32767.0, -32767, 32767).astype(np.int16)

    wav_path = tmp_path / "shipsear_4ch_52k7.wav"
    sidecar_path = tmp_path / "shipsear_4ch_52k7.yaml"
    wavfile.write(str(wav_path), fs, audio_i16)

    rc = odi.main([str(wav_path), "--sidecar-out", str(sidecar_path), "--pitch-m", "0.032"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["kind"] == "wav"
    assert summary["sample_rate_hz"] == pytest.approx(52734.0)
    assert summary["nyquist_hz"] == pytest.approx(26367.0)
    assert summary["n_channels"] == 4
    assert summary["covers_popoto_23khz"] is True
    assert summary["covers_popoto_full_band_18_38khz"] is False
    assert summary["popoto_band_overlap_hz"] == pytest.approx([18000.0, 26367.0])

    # Contrast: a 32 kHz (DeepShip-rate) WAV has Nyquist 16 kHz < 23 kHz:
    deepship_wav = tmp_path / "deepship_32k.wav"
    wavfile.write(str(deepship_wav), 32000, audio_i16[:32000, :1])
    low_summary = odi.inspect_path(deepship_wav)
    assert low_summary["covers_popoto_23khz"] is False
    assert low_summary["popoto_band_overlap_hz"] == []

    # Verify YAML sidecar has zero malformed `e3` string floats under plain PyYAML 1.1:
    sidecar_doc = yaml.safe_load(sidecar_path.read_text(encoding="utf-8"))
    bad_numbers = list(_numberish_strings(sidecar_doc))
    assert not bad_numbers, f"sidecar contains PyYAML string-parsed exponents: {bad_numbers}"

    # Verify WavSource reads the generated sidecar cleanly:
    with WavSource(str(sidecar_path)) as src:
        assert len(src) == 1 and src.dropped_pings == 0
        ping = src.read(0)
        assert ping.samples.n_channels == 4
        assert ping.samples.sample_rate == pytest.approx(52734.0)

    # Fit `gpusonar.sim.noise_fit` on the sidecar (preserving element positions) and via fit_noise CLI:
    rec = nf.load_recording(str(sidecar_path))
    assert rec.sample_rate == pytest.approx(52734.0)
    assert rec.positions is not None and rec.positions.shape == (4, 3)
    model = nf.fit(rec, nfft=512, smooth=1)
    freqs, psd = model.psd()
    assert psd.shape[1] == 4 and freqs.max() == pytest.approx(52734.0 / 2.0, rel=1.0e-2)
    coh = model.coherence()
    assert float(np.mean(np.abs(coh[1:64, 0, 1]))) > 0.25  # common noise induces cross-channel coherence

    model_h5 = tmp_path / "fitted_shipsear_noise.h5"
    import tools.fit_noise as fit_noise_cli
    assert fit_noise_cli.main([str(sidecar_path), "--out", str(model_h5), "--nfft", "512", "--check"]) == 0
    assert model_h5.exists() and model_h5.stat().st_size > 0


# =================================================================================================
# 4. Vendor binary headers (.oculus / .aris), docs audit, and CLI `--help`
# =================================================================================================

def test_oculus_and_aris_binary_headers_and_docs_audit(tmp_path):
    odi = _load_inspect_module()

    # Synthetic Blueprint Subsea Oculus M750d (partNumber = 1032) header with magic 0x4f53:
    oculus_path = tmp_path / "sample_m750d.oculus"
    oculus_hdr = struct.pack("<HHHHHIH", 0x4F53, 1, 0, 0x0023, 2, 256, 1032) + b"\x00" * 256
    oculus_path.write_bytes(oculus_hdr)
    oc_info = odi.inspect_path(oculus_path)
    assert oc_info["kind"] == "oculus_raw"
    assert oc_info["magic_hex"] == "0x4f53"
    assert oc_info["part_number"] == 1032
    assert "M750d" in oc_info["model"]
    assert oc_info["matched_gpusonar_config"] == "fls_750k"

    # Synthetic SoundMetrics ARIS Explorer (magic 0x00534c46, 128 beams, 1024 samples, 1.5-8.5 m):
    aris_path = tmp_path / "tank_debris.aris"
    aris_hdr = struct.pack(
        "<IIIIIfIIffII",
        0x00534C46,   # magic "FLS\0"
        120,          # frame_count
        15,           # frame_rate_fps
        1,            # high_res
        128,          # num_beams
        3000000.0,    # sample_rate_hz
        1024,         # samples_per_channel
        18,           # receiver_gain_db
        1.5,          # window_start_m
        7.0,          # window_length_m
        0,            # reverse
        9001,         # serial_number
    ) + b"\x00" * 64
    aris_path.write_bytes(aris_hdr)
    ar_info = odi.inspect_path(aris_path)
    assert ar_info["kind"] == "aris_raw"
    assert ar_info["magic_hex"] == "0x00534c46"
    assert ar_info["num_beams"] == 128
    assert ar_info["samples_per_beam"] == 1024
    assert ar_info["range_span_m"] == pytest.approx([1.5, 8.5])

    # Documentation completeness & strict distribution-limited report check:
    assert DOC_PATH.exists(), f"missing {DOC_PATH}"
    doc_text = DOC_PATH.read_text(encoding="utf-8")
    for required_term in ("Watermark", "AirSAS", "SWellEx-96", "Oculus", "ARIS", "ShipsEar", "BCH1", "NOF1", "NCS1"):
        assert required_term in doc_text, f"{DOC_PATH.name} must document {required_term!r}"
    forbidden_report_id = "94" + "07"
    assert forbidden_report_id not in doc_text, "OPEN_DATASETS_FOR_CALIBRATION.md must not reference limited report"

    # CLI --help exits 0:
    proc = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "open_data_inspect.py" in proc.stdout
