"""End-to-end tests for sparse 1..N hydrophone calibration (active & passive, .h5 & .wav+sidecar)
and real-world FLS vendor log readers (.oculus, .aris), TVG/display inversion, and geometry checks."""

from __future__ import annotations

import copy
import struct
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.io import wavfile

import gpusonar as gs
from gpusonar import simcal
from gpusonar.config import load_scenario_config, load_sonar_config
from gpusonar.sim import noise as noise_models
from gpusonar.sim import run_scenario
from gpusonar.sonar import SonarModel
from tests.python.test_yaml_numbers import numberish_strings

HOST = gs.core.Backend.Host

TRUE_HYDRO_BOTTOM_OFFSET_DB = 5.5
TRUE_HYDRO_NOISE_DB = 58.0


def _base_popoto_hydro_scenario(n_elements: int = 8, water_depth_m: float = 35.0) -> dict:
    """Compact shallow-water Popoto active scenario where bottom onset is at 25 m and noise
    takes over past 90 m, running in <1 s on CPU."""
    sonar_over: dict = {
        "transmit": {
            "lever_arm": [0.0, 0.0, 0.0],
            "waveform": {
                "type": "lfm",
                "f_start": 20.0e+3,
                "f_stop": 32.0e+3,
                "duration": 4.0e-3,
                "window_alpha": 0.1,
                "source_level_db_rms": 172.0,
            },
        },
        "receive": {
            "kind": "real",
            "sample_rate": 80.0e+3,
            "adc_bits": 24,
            "adc_full_scale": 2.61,
            "sensitivity_db": -208.0,
            "gain_db": 43.0,
            "window": {"range": [4.0, 135.0]},
        },
    }
    if n_elements != 8:
        sonar_over["array"] = {
            "layout_choice": "dense",
            "layouts": {
                "dense": {"layout": "uniform_line", "count": int(n_elements), "pitch": 0.027},
            },
        }
    cfg = load_scenario_config(
        "popoto_trial_100m",
        {
            "fidelity": "free_field",
            "sonar_overrides": sonar_over,
            "environment": {"water_depth_m": float(water_depth_m), "water_depth_known": True},
            "platform": {"position": [0.0, 0.0, 10.0], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
            "pings": {"count": 5, "interval": 1.0},
            "scene": [
                {"type": "points", "label": "beacon", "positions": [[22.0, 48.0, 15.0]], "target_strength_db": 14.0},
            ],
            "reverberation": [{"mu_db": -27.0}],
            "receiver": {"adc": False, "ambient_noise": {"level_db": 45.0}},
            "seed": 314,
        },
    )
    cfg.pop("propagation", None)
    return cfg


@pytest.fixture(scope="module")
def popoto_8ch_hidden_records():
    """Simulate 8-hydrophone Popoto pings with hidden bottom +5.5 dB and noise 58.0 dB."""
    cfg = _base_popoto_hydro_scenario(n_elements=8, water_depth_m=35.0)
    cfg["reverberation"][0]["offset_db"] = TRUE_HYDRO_BOTTOM_OFFSET_DB
    cfg["receiver"]["ambient_noise"] = {"level_db": TRUE_HYDRO_NOISE_DB}
    cfg["seed"] = 777
    return run_scenario(cfg, backend=HOST).records


# --- Part A.1: 4-hydrophone active calibration (.h5, channel subset, .wav + sidecar, CLI) ---------

def test_four_hydrophone_active_calibration_direct_and_subset(popoto_8ch_hidden_records):
    # 1) Direct 4-element sonar config with 4-channel records.
    cfg_4el = _base_popoto_hydro_scenario(n_elements=4, water_depth_m=35.0)
    cfg_4el_truth = copy.deepcopy(cfg_4el)
    cfg_4el_truth["reverberation"][0]["offset_db"] = TRUE_HYDRO_BOTTOM_OFFSET_DB
    cfg_4el_truth["receiver"]["ambient_noise"] = {"level_db": TRUE_HYDRO_NOISE_DB}
    cfg_4el_truth["seed"] = 404
    recs_4el = run_scenario(cfg_4el_truth, backend=HOST).records
    assert recs_4el[0].samples.array.shape[0] == 4

    cal_direct = simcal.calibrate_hydrophones(recs_4el, cfg_4el, pings=4, bins=64, backend=HOST)
    assert cal_direct.n_channels == 4
    assert cal_direct.rms_residual_db < 1.5
    assert cal_direct.boundaries[0]["constrained"]
    assert cal_direct.boundaries[0]["offset_db"] == pytest.approx(TRUE_HYDRO_BOTTOM_OFFSET_DB, abs=1.2)
    assert cal_direct.noise_constrained
    assert cal_direct.fitted_noise_level_db == pytest.approx(TRUE_HYDRO_NOISE_DB, abs=1.2)
    assert cal_direct.geometry_warning is None

    # 2) Slicing 4 hydrophones (channels 0,1,2,3) out of the 8-element Popoto scenario.
    cfg_8el = _base_popoto_hydro_scenario(n_elements=8, water_depth_m=35.0)
    cal_subset = simcal.calibrate_hydrophones(
        popoto_8ch_hidden_records,
        cfg_8el,
        channels=[0, 1, 2, 3],
        pings=4,
        bins=64,
        backend=HOST,
    )
    assert cal_subset.n_channels == 4 and cal_subset.sonar_n_channels == 8
    assert cal_subset.channels == [0, 1, 2, 3]
    assert "array_slice_note" in cal_subset.diagnostics
    assert cal_subset.rms_residual_db < 1.5
    assert cal_subset.boundaries[0]["offset_db"] == pytest.approx(TRUE_HYDRO_BOTTOM_OFFSET_DB, abs=1.2)
    assert cal_subset.fitted_noise_level_db == pytest.approx(TRUE_HYDRO_NOISE_DB, abs=1.2)


def test_four_hydrophone_wav_sidecar_roundtrip_and_cli(popoto_8ch_hidden_records, tmp_path):
    from tools import calibrate_sim

    # Export channels [0, 1, 2, 3] of the 8-channel Popoto records to a 4-channel float32 .wav + sidecar .yaml.
    recs = popoto_8ch_hidden_records
    r0 = recs[0]
    fs = int(round(r0.samples.sample_rate))
    full_scale_v = 2.61
    win_start = float(r0.samples.start_time)
    win_dur = r0.samples.n_samples / float(fs)
    interval_s = 0.25
    gap_samples = int(round(interval_s * fs))
    total_samples = len(recs) * gap_samples + r0.samples.n_samples + 100
    stream = np.zeros((4, total_samples), dtype=np.float32)

    ping_times = []
    for k, rec in enumerate(recs):
        t_tx = 0.02 + k * interval_s
        ping_times.append(round(t_tx, 6))
        i0 = int(round((t_tx + win_start) * fs))
        arr4 = np.asarray(rec.samples.array[:4], dtype=np.float32) / full_scale_v
        stream[:, i0 : i0 + arr4.shape[1]] += arr4

    wav_path = tmp_path / "popoto_4ch.wav"
    wavfile.write(wav_path, fs, stream.T)

    rx_pos_4 = [[float(v) for v in r0.geometry.rx[c].lever_arm] for c in range(4)]
    sidecar_path = tmp_path / "popoto_4ch.yaml"
    sidecar_cfg = {
        "array_id": "popoto_4ch_logger",
        "mode": "flank",
        "file": wav_path.name,
        "fs": float(fs),
        "scale": full_scale_v,
        "sensitivity_db": -208.0,
        "gain_db": 43.0,
        "rx_positions": rx_pos_4,
        "boresight": [0.0, 1.0, 0.0],
        "pose": {"position": [0.0, 0.0, 10.0], "rpy": [0.0, 0.0, 0.0]},
        "sound_speed": float(r0.environment.sound_speed),
        "environment": {"sound_speed": float(r0.environment.sound_speed), "water_depth": 35.0},
        "transmit": {
            "lever_arm": [0.0, 0.0, 0.0],
            "waveform": {
                "type": "lfm",
                "f_start": 20.0e+3,
                "f_stop": 32.0e+3,
                "duration": 4.0e-3,
                "window_alpha": 0.1,
                "source_level_db_rms": 172.0,
            },
        },
        "pings": {
            "times": ping_times,
            "window": [win_start, win_dur],
        },
    }
    sidecar_path.write_text(simcal.format_overrides_yaml(sidecar_cfg), encoding="utf-8")

    scen_cfg = _base_popoto_hydro_scenario(n_elements=8, water_depth_m=35.0)
    scen_path = tmp_path / "scenario_base.yaml"
    # Save a clean scenario YAML for the CLI subcommand.
    scen_raw = {
        "name": "hydro_cli_test",
        "sonar": "popoto_8",
        "fidelity": "free_field",
        "sonar_overrides": scen_cfg["sonar_overrides"],
        "environment": {"base": "coastal_12c_sand", "water_depth_m": 35.0, "absorption": "ainslie_mccolm"},
        "platform": {"position": [0.0, 0.0, 10.0], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
        "pings": {"count": 5, "interval": 1.0},
        "scene": [],
        "reverberation": [{"mu_db": -27.0}],
        "receiver": {"adc": False, "ambient_noise": {"level_db": 45.0}},
        "seed": 314,
    }
    scen_path.write_text(simcal.format_overrides_yaml(scen_raw), encoding="utf-8")

    out_yaml = tmp_path / "hydro_overrides.yaml"
    out_diag = tmp_path / "hydro_diag.json"
    out_plot = tmp_path / "hydro_fit.png"
    rc = calibrate_sim.main([
        "hydrophones",
        "--wav", str(wav_path),
        "--sidecar", str(sidecar_path),
        "--scenario", str(scen_path),
        "--pings", "4",
        "--bins", "64",
        "--out-overrides", str(out_yaml),
        "--out-diagnostics", str(out_diag),
        "--plot", str(out_plot),
    ])
    assert rc == 0
    assert out_yaml.is_file() and out_diag.is_file() and out_plot.is_file()

    # Check YAML 1.1 float strictness (no strings for numbers under plain yaml.safe_load).
    parsed = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert list(numberish_strings(parsed)) == []
    assert parsed["reverberation"][0]["mu_db"] == pytest.approx(-27.0)
    assert parsed["reverberation"][0]["offset_db"] == pytest.approx(TRUE_HYDRO_BOTTOM_OFFSET_DB, abs=1.3)
    assert parsed["receiver"]["ambient_noise"]["level_db"] == pytest.approx(TRUE_HYDRO_NOISE_DB, abs=1.3)


def test_multipath_geometry_check_and_pairwise_coherence_6_pairs(popoto_8ch_hidden_records):
    recs_4 = [simcal._slice_record_channels(r, [0, 1, 2, 3]) for r in popoto_8ch_hidden_records]

    # True water depth is 35.0 m (sonar at 10.0 m -> first bottom bounce at 25.0 m).
    cfg_ok = _base_popoto_hydro_scenario(n_elements=4, water_depth_m=35.0)
    geo_ok = simcal.estimate_hydrophone_multipath_geometry(recs_4, cfg_ok, backend=HOST)
    assert geo_ok["geometry_ok"] and geo_ok["geometry_warning"] is None
    assert geo_ok["estimated_bottom_range_m"] == pytest.approx(25.0, abs=3.0)
    assert geo_ok["estimated_water_depth_m"] == pytest.approx(35.0, abs=3.0)

    # Intentionally wrong scenario water_depth_m = 65.0 m (expects bottom bounce at 55.0 m -> 30 m off!).
    cfg_wrong = _base_popoto_hydro_scenario(n_elements=4, water_depth_m=65.0)
    geo_bad = simcal.estimate_hydrophone_multipath_geometry(recs_4, cfg_wrong, backend=HOST)
    assert not geo_bad["geometry_ok"]
    assert geo_bad["geometry_warning"] is not None
    assert "65.0 m" in geo_bad["geometry_warning"]

    # Pairwise coherence on 4 hydrophones -> C(4, 2) = 6 pairs, isotropic tail + GCC-PHAT beacon echo bearing.
    # Beacon is at [22.0, 48.0, 15.0] relative to [0, 0, 10] with boresight +y, axis +x -> atan2(22, 48) = +24.6 deg!
    coh = simcal.compute_pairwise_coherence(recs_4, tail_fraction=0.35)
    assert coh["n_channels"] == 4 and coh["n_pairs"] == 6
    assert coh["isotropic_rms_residual"] < 0.25
    assert coh["directional_echo_detected"]
    assert coh["dominant_echo_bearing_deg"] == pytest.approx(np.degrees(np.arctan2(22.0, 48.0)), abs=3.0)


def test_cw_hydrophone_envelope_observation():
    cfg = _base_popoto_hydro_scenario(n_elements=4, water_depth_m=35.0)
    cfg["sonar_overrides"]["transmit"]["waveform"] = {
        "type": "cw",
        "f_start": 27.5e+3,
        "f_stop": 27.5e+3,
        "duration": 2.0e-3,
        "window_alpha": 0.2,
        "source_level_db_rms": 172.0,
    }
    cfg["pings"]["count"] = 3
    recs = run_scenario(cfg, backend=HOST).records
    obs = simcal.observe_hydrophone_records(recs, bins=40, backend=HOST)
    assert obs.n_channels == 4 and len(obs.ranges) == 40
    assert np.all(obs.profile > 0.0)


# --- Part A.2: 4-hydrophone passive calibration (.wav + sidecar, 6-baseline GCC-PHAT, CLI) --------

def test_four_hydrophone_passive_calibration_and_cli(tmp_path):
    from tools import calibrate_sim

    rng = np.random.default_rng(2026)
    fs = 32000.0
    duration_s = 4.0
    n_samples = int(fs * duration_s)
    c = 1500.0

    # 4-hydrophone 2-D horizontal array (square of side 0.12 m, boresight +y, across +x) -> 6 baselines, 360-deg unambiguous!
    rx_pos = np.array([
        [-0.06, -0.06, 0.0],
        [+0.06, -0.06, 0.0],
        [+0.06, +0.06, 0.0],
        [-0.06, +0.06, 0.0],
    ], dtype=np.float64)
    sens_db = -200.0
    gain_db = 40.0
    sens_total = sens_db + gain_db

    true_level_1khz_db = 56.0
    true_slope_dec = -16.0  # -16 dB/decade ocean wind/shipping slope

    def amb_spec(f):
        f_arr = np.maximum(np.asarray(f, dtype=np.float64), 20.0)
        return true_level_1khz_db + true_slope_dec * np.log10(f_arr / 1000.0)

    amb_volts = noise_models.gaussian_noise(
        n_samples, fs, amb_spec, rng, positions=rx_pos, sound_speed=c, sensitivity_db=sens_total, coherence="isotropic"
    ).astype(np.float64)

    # Add a localized directional vessel radiator at bearing +35.0 deg (forward=+y, across=+x).
    true_bearing_deg = 35.0
    b_rad = np.radians(true_bearing_deg)
    u_ship = np.array([np.sin(b_rad), np.cos(b_rad), 0.0], dtype=np.float64)  # [x=across, y=forward, z]

    # Broadband ship cavitation signal ~ +7 dB above ambient across 300 Hz..12 kHz, fractionally delayed per hydrophone.
    f_rfft = np.fft.rfftfreq(n_samples, 1.0 / fs)
    ship_psd_db = (true_level_1khz_db + 7.5) + true_slope_dec * np.log10(np.maximum(f_rfft, 20.0) / 1000.0)
    ship_psd_volts = np.power(10.0, (ship_psd_db + sens_total) / 10.0)
    ship_psd_volts[(f_rfft < 250.0) | (f_rfft > 13000.0)] = 0.0
    ship_spec = (rng.standard_normal(len(f_rfft)) + 1j * rng.standard_normal(len(f_rfft))) * np.sqrt(
        ship_psd_volts * fs * n_samples / 4.0
    )
    tau_ch = (rx_pos @ u_ship) / c
    # x_m(t) = s(t + tau_m) -> X_m(f) = S(f) * exp(+i 2 pi f tau_m)
    ship_volts = np.fft.irfft(
        ship_spec[None, :] * np.exp(1j * 2.0 * np.pi * f_rfft[None, :] * tau_ch[:, None]),
        n=n_samples,
        axis=1,
    )

    total_volts = amb_volts + ship_volts
    full_scale = float(np.max(np.abs(total_volts)) * 1.25)
    wav_path = tmp_path / "passive_4ch.wav"
    pcm16 = np.clip(np.round((total_volts / full_scale) * 32767.0), -32768, 32767).astype(np.int16)
    wavfile.write(wav_path, int(fs), pcm16.T)

    sidecar_path = tmp_path / "passive_4ch.yaml"
    sidecar_data = {
        "array_id": "quad_hydrophone",
        "mode": "flank",
        "file": wav_path.name,
        "fs": fs,
        "scale": full_scale,
        "sensitivity_db": sens_db,
        "gain_db": gain_db,
        "rx_positions": rx_pos.tolist(),
        "boresight": [0.0, 1.0, 0.0],
        "sound_speed": c,
    }
    sidecar_path.write_text(simcal.format_overrides_yaml(sidecar_data), encoding="utf-8")

    res = simcal.calibrate_passive_hydrophones(
        wav_path,
        "popoto_passive_moving_ships",
        sidecar=sidecar_path,
        f_band=(300.0, 12000.0),
    )
    print(res.report())
    assert res.n_channels == 4
    assert res.directional_source_detected
    assert res.dominant_source_bearing_deg == pytest.approx(true_bearing_deg, abs=2.5)
    assert res.tdoa_consistency_rms_s < 15.0e-6
    assert res.spectral_level_db_1khz == pytest.approx(true_level_1khz_db, abs=1.8)
    assert res.spectral_slope_db_per_decade == pytest.approx(true_slope_dec, abs=3.0)
    assert res.excess_tonal_or_ship_db > 3.5
    assert res.diagnostics["suggested_ship_source"]["signal"]["type"] == "ship_signature"

    # Also test CLI `--passive` + `--noise-model-out` + `--out-overrides`.
    out_yaml = tmp_path / "passive_over.yaml"
    out_h5 = tmp_path / "fitted_noise.h5"
    rc = calibrate_sim.main([
        "hydrophones",
        "--wav", str(wav_path),
        "--sidecar", str(sidecar_path),
        "--scenario", "popoto_passive_moving_ships",
        "--passive",
        "--noise-model-out", str(out_h5),
        "--out-overrides", str(out_yaml),
    ])
    assert rc == 0
    assert out_yaml.is_file() and out_h5.is_file()
    parsed = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert list(numberish_strings(parsed)) == []
    assert parsed["receiver"]["ambient_noise"]["model"] == "fitted"


# --- Part B: Vendor FLS logs (.oculus, .aris), Un-TVG & Bottom-Onset Geometry Check ---------------

def _pack_oculus_v1_ping(
    amp_u8: np.ndarray,
    bearings_deg: np.ndarray,
    *,
    ping_id: int = 1,
    frequency_hz: float = 750.0e3,
    sound_speed: float = 1500.0,
    range_res_m: float = 0.04,
) -> bytes:
    """Build a byte-accurate Blueprint Subsea Oculus SimplePingResult v1 (122-byte header) packet."""
    n_ranges, n_beams = amp_u8.shape
    bearings_i16 = np.round(bearings_deg * 100.0).astype("<i2").tobytes()
    img_bytes = np.ascontiguousarray(amp_u8, dtype=np.uint8).tobytes()
    img_offset = 122 + len(bearings_i16)
    img_size = len(img_bytes)
    msg_size = img_offset + img_size
    payload_size = msg_size - 16

    head = struct.pack("<HHHHHIH", 0x4F53, 1, 0, 0x0023, 1, payload_size, 0)
    fire_tail = struct.pack("<BBBBBdddd", 1, 10, 0xff, 0, 0x01, n_ranges * range_res_m, 50.0, sound_speed, 35.0)
    ping_body = (
        struct.pack("<IIddddIB", ping_id, 0, frequency_hz, 12.0, 2.0, sound_speed, 100, 0)
        + struct.pack("<dHHIII", range_res_m, n_ranges, n_beams, img_offset, img_size, msg_size)
    )
    assert len(head) + len(fire_tail) + len(ping_body) == 122
    return head + fire_tail + ping_body + bearings_i16 + img_bytes


def _pack_oculus_v2_ping_u16(
    amp_u16: np.ndarray,
    bearings_deg: np.ndarray,
    *,
    ping_id: int = 10,
    frequency_hz: float = 1200.0e3,
    sound_speed: float = 1492.0,
    range_res_m: float = 0.025,
) -> bytes:
    """Build a byte-accurate Blueprint Subsea Oculus SimplePingResult2 v2 (202-byte header, uint16) packet."""
    n_ranges, n_beams = amp_u16.shape
    bearings_i16 = np.round(bearings_deg * 100.0).astype("<i2").tobytes()
    img_bytes = np.ascontiguousarray(amp_u16, dtype="<u2").tobytes()
    img_offset = 202 + len(bearings_i16)
    img_size = len(img_bytes)
    msg_size = img_offset + img_size
    payload_size = msg_size - 16

    head = struct.pack("<HHHHHIH", 0x4F53, 2, 0, 0x0023, 2, payload_size, 0)
    fire2_tail = struct.pack("<BBBBBddddI8I", 2, 15, 0xff, 0, 0x03, n_ranges * range_res_m, 40.0, sound_speed, 34.0, 0, *([0] * 8))
    assert len(head) + len(fire2_tail) == 89
    ping2_body = (
        struct.pack("<IIddddddddB", ping_id, 0, frequency_hz, 11.5, 3.0, 90.0, -5.0, 0.5, sound_speed, 12.34, 1)
        + struct.pack("<dHH7I", range_res_m, n_ranges, n_beams, 0, 0, 0, 0, img_offset, img_size, msg_size)
    )
    assert len(head) + len(fire2_tail) + len(ping2_body) == 202
    return head + fire2_tail + ping2_body + bearings_i16 + img_bytes


def _pack_aris_file(
    frames_u8: np.ndarray,
    *,
    win_start_m: float = 1.5,
    win_len_m: float = 18.0,
    frequency_khz: float = 1800.0,
    sound_speed: float = 1488.0,
) -> bytes:
    """Build a byte-accurate SoundMetrics ARIS `.aris` file (`0x00534c46` = 'FLS\\0')."""
    n_frames, n_samples, n_beams = frames_u8.shape
    file_hdr = bytearray(1024)
    struct.pack_into(
        "<IIIIIfIIffII",
        file_hdr,
        0,
        0x00534C46,
        n_frames,
        15,
        1,
        n_beams,
        125000.0,
        n_samples,
        18,
        win_start_m,
        win_len_m,
        0,
        98765,
    )
    chunks = [bytes(file_hdr)]
    for k in range(n_frames):
        f_hdr = bytearray(1024)
        struct.pack_into("<I", f_hdr, 0, k)
        struct.pack_into("<I", f_hdr, 12, 0x00534C46)
        struct.pack_into("<ff", f_hdr, 52, win_start_m, win_len_m)
        struct.pack_into("<f", f_hdr, 208, sound_speed)
        struct.pack_into("<f", f_hdr, 288, frequency_khz)
        chunks.append(bytes(f_hdr))
        chunks.append(np.ascontiguousarray(frames_u8[k], dtype=np.uint8).tobytes())
    return b"".join(chunks)


def test_oculus_v1_and_v2_clean_room_reader(tmp_path):
    rng = np.random.default_rng(11)
    n_ranges, n_beams = 80, 64
    bearings_deg = np.linspace(-60.0, 60.0, n_beams)

    # v1 file with arbitrary ViewPoint log wrapper bytes before each 0x4f53 sync marker.
    amp0 = rng.integers(20, 240, size=(n_ranges, n_beams), dtype=np.uint8)
    amp1 = rng.integers(20, 240, size=(n_ranges, n_beams), dtype=np.uint8)
    oc_v1 = tmp_path / "dive_v1.oculus"
    oc_v1.write_bytes(
        b"VIEWPOINT_LOG_HDR\x00\x01\x02"
        + _pack_oculus_v1_ping(amp0, bearings_deg, ping_id=101, frequency_hz=750.0e3, range_res_m=0.05)
        + b"\xaa\xbb\xcc\xdd"
        + _pack_oculus_v1_ping(amp1, bearings_deg, ping_id=102, frequency_hz=750.0e3, range_res_m=0.05)
    )
    parsed_v1 = simcal.read_oculus_frames(oc_v1)
    assert parsed_v1.vendor == "oculus"
    assert parsed_v1.frames.shape == (2, n_ranges, n_beams)
    assert parsed_v1.frequency_hz == pytest.approx(750.0e3)
    assert parsed_v1.range_resolution_m == pytest.approx(0.05)
    assert len(parsed_v1.r_edges_m) == n_ranges + 1 and parsed_v1.r_edges_m[-1] == pytest.approx(n_ranges * 0.05)
    assert np.allclose(parsed_v1.bearings_deg, bearings_deg, atol=0.02)
    assert np.allclose(parsed_v1.frames[0], (amp0.astype(float) / 255.0) ** 2)

    # v2 file with 16-bit samples.
    u16_0 = rng.integers(500, 60000, size=(n_ranges, n_beams), dtype=np.uint16)
    oc_v2 = tmp_path / "dive_v2.oculus"
    oc_v2.write_bytes(_pack_oculus_v2_ping_u16(u16_0, bearings_deg, ping_id=201))
    parsed_v2 = simcal.read_oculus_frames(oc_v2)
    assert parsed_v2.metadata["msg_version"] == 2 and parsed_v2.metadata["sample_bits"] == 16
    assert parsed_v2.frequency_hz == pytest.approx(1200.0e3)
    assert parsed_v2.sound_speed_m_s == pytest.approx(1492.0)
    assert np.allclose(parsed_v2.frames[0], (u16_0.astype(float) / 65535.0) ** 2)


def test_aris_clean_room_reader_and_cli_fls(tmp_path):
    from tools import calibrate_sim

    n_frames, n_samples, n_beams = 3, 120, 96
    span_db = 80.0
    r_edges = np.linspace(5.0, 65.0, n_samples + 1)
    r_centres = 0.5 * (r_edges[:-1] + r_edges[1:])
    # Synthetic linear power decaying as r^-3 -> dB mapped to uint8 [0..255].
    true_rel_db = -30.0 * np.log10(r_centres / r_centres[0])
    true_rel_db = np.clip(true_rel_db, -span_db, 0.0)
    u8_col = np.round((true_rel_db / span_db + 1.0) * 255.0).astype(np.uint8)
    frames_u8 = np.broadcast_to(u8_col[None, :, None], (n_frames, n_samples, n_beams)).copy()

    aris_path = tmp_path / "sample.aris"
    aris_path.write_bytes(_pack_aris_file(frames_u8, win_start_m=5.0, win_len_m=60.0, frequency_khz=1800.0))

    parsed = simcal.read_aris_frames(aris_path, display_db_span=span_db)
    assert parsed.vendor == "aris"
    assert parsed.frames.shape == (n_frames, n_samples, n_beams)
    assert parsed.metadata["num_beams"] == 96
    assert parsed.r_edges_m[0] == pytest.approx(5.0) and parsed.r_edges_m[-1] == pytest.approx(65.0)
    assert parsed.frequency_hz == pytest.approx(1.8e6)
    recovered_db = 10.0 * np.log10(parsed.frames[0, :, 0])
    assert np.allclose(recovered_db, true_rel_db, atol=0.35)

    # Verify CLI `calibrate_sim.py fls --aris` executes cleanly on a compact FLS scenario.
    fls_scen = tmp_path / "aris_scen.yaml"
    fls_scen.write_text(
        simcal.format_overrides_yaml({
            "name": "aris_cal_test",
            "sonar": "fls_120k",
            "fidelity": "free_field",
            "sonar_overrides": {
                "array": {"count": 16, "pitch": 0.006},
                "receive": {"kind": "baseband", "sample_rate": 20000.0, "window": {"range": [4.0, 70.0]}},
            },
            "environment": {"base": "coastal_12c_sand", "water_depth_m": 15.0},
            "platform": {"position": [0.0, 0.0, 10.0], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
            "pings": {"count": 2, "interval": 0.5},
            "scene": [],
            "reverberation": [{"mu_db": -27.0}],
            "receiver": {"adc": False, "ambient_noise": {"level_db": 40.0}},
            "seed": 12,
        }),
        encoding="utf-8",
    )
    out_yaml = tmp_path / "aris_over.yaml"
    rc = calibrate_sim.main([
        "fls",
        "--aris", str(aris_path),
        "--scenario", str(fls_scen),
        "--anchor", "boundary:0",
        "--out", str(out_yaml),
    ])
    assert rc == 0 and out_yaml.is_file()


def test_observe_tvg_corrected_frames_and_fls_bottom_onset_warning():
    n_ranges, n_beams = 120, 48
    r_edges = np.linspace(5.0, 65.0, n_ranges + 1)
    r = 0.5 * (r_edges[:-1] + r_edges[1:])
    alpha = 0.04  # dB/m one-way

    # Physical true power: quiet water column before r_onset = 18 m, sharp bottom onset at 18 m, then r^-3 * 10^(-2*alpha*r/10).
    onset_step = 1.0 / (1.0 + np.exp(-(r - 18.0) / 0.4))
    p_true = 1.0e-5 + onset_step * 2.0 * (r / 18.0) ** (-3.0) * np.power(10.0, -2.0 * alpha * r / 10.0)

    # Apply firmware TVG `20 log10(r) + 2 alpha r` and compress into 8-bit `uint8_db` with 45 dB display span.
    tvg_db = 20.0 * np.log10(r) + 2.0 * alpha * r
    p_baked = p_true * np.power(10.0, tvg_db / 10.0)
    p_baked_norm = p_baked / p_baked.max()
    span_db = 45.0
    db_disp = np.clip(10.0 * np.log10(p_baked_norm), -span_db, 0.0)
    u8_frames = np.round((db_disp / span_db + 1.0) * 255.0).astype(np.uint8)
    u8_frames_3d = np.broadcast_to(u8_frames[None, :, None], (2, n_ranges, n_beams)).copy()

    obs = simcal.observe_tvg_corrected_frames(
        u8_frames_3d,
        r_edges,
        input_scale="uint8_db",
        display_db_span=span_db,
        undo_tvg_spreading=20.0,
        undo_tvg_alpha_db_per_m=alpha,
        bins=n_ranges,
    )
    # Relative range shape (normalised at peak) must match true un-TVG physical range decay!
    rec_rel_db = 10.0 * np.log10(obs.profile / obs.profile.max())
    true_rel_db = 10.0 * np.log10(p_true / p_true.max())
    inside = db_disp > -span_db + 1.0
    assert np.allclose(rec_rel_db[inside], true_rel_db[inside], atol=0.25)

    # Check FLS bottom-onset geometry diagnostic:
    # With downward tilt 15 deg (`tilt_up_deg: -15`) and vertical_deg 20 -> max grazing 25 deg.
    # True onset 18 m corresponds to altitude 18 * sin(25 deg) = 7.6 m (e.g. sonar 10 m, water_depth 17.6 m).
    obs_db = 10.0 * np.log10(obs.profile)
    cfg_matched = load_scenario_config(
        "fls_120k_transit",
        {
            "sonar_overrides": {"fov": {"vertical_deg": 20.0, "tilt_up_deg": -15.0}},
            "environment": {"water_depth_m": 18.0},
            "platform": {"position": [0.0, 0.0, 10.0], "rpy": [0.0, 0.0, 0.0]},
        },
    )
    chk_ok = simcal.check_fls_bottom_onset(obs.ranges, obs_db, cfg_matched, max_grazing_deg=25.0)
    assert chk_ok["estimated_bottom_onset_m"] == pytest.approx(18.0, abs=1.5)
    assert chk_ok["geometry_warning"] is None

    # Wrong water_depth_m = 55.0 (altitude 45 m -> expected onset 106.5 m vs observed 18.0 m) MUST warn!
    cfg_wrong_alt = load_scenario_config(
        "fls_120k_transit",
        {
            "sonar_overrides": {"fov": {"vertical_deg": 20.0, "tilt_up_deg": -15.0}},
            "environment": {"water_depth_m": 55.0},
            "platform": {"position": [0.0, 0.0, 10.0], "rpy": [0.0, 0.0, 0.0]},
        },
    )
    chk_bad = simcal.check_fls_bottom_onset(obs.ranges, obs_db, cfg_wrong_alt)
    assert chk_bad["geometry_warning"] is not None
    assert "disagrees with scenario expected onset" in chk_bad["geometry_warning"]


def test_passive_ship_signature_on_4ch_popoto_subset(popoto_8ch_hidden_records):
    """Simulate a D-305 `ship_signature` radiator at +35 deg on 4 channels of Popoto (`transmit=False`)
    and verify `calibrate_passive_hydrophones` recovers bearing within 3 deg, plus `fit_sound_speed`."""
    # 1) Passive `ship_signature` scenario on 4 linear hydrophones (0.04 m pitch along +x, boresight +y).
    ship_bearing_deg = 35.0
    b_rad = np.radians(ship_bearing_deg)
    r_ship = 400.0
    cfg_pass = load_scenario_config(
        "popoto_trial_100m",
        {
            "fidelity": "free_field",
            "sonar_overrides": {
                "array": {
                    "layout_choice": "dense",
                    "layouts": {"dense": {"layout": "uniform_line", "count": 4, "pitch": 0.04}},
                },
                "receive": {
                    "kind": "real",
                    "sample_rate": 32.0e+3,
                    "sensitivity_db": -208.0,
                    "gain_db": 43.0,
                    "window": {"start": 0.0, "samples": 64000},
                },
            },
            "environment": {"water_depth_m": 60.0, "sound_speed_m_s": 1500.0, "overrides": {"sound_speed_m_s": "test"}},
            "platform": {"position": [0.0, 0.0, 15.0], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
            "pings": {"count": 2, "interval": 2.0, "transmit": False},
            "scene": [],
            "reverberation": [],
            "sources": [
                {
                    "label": "coaster",
                    "origin": [float(r_ship * np.sin(b_rad)), float(r_ship * np.cos(b_rad)), 4.0],
                    "velocity": [0.0, 0.0, 0.0],
                    "signal": {
                        "type": "ship_signature",
                        "speed_kts": 15.0,
                        "length_m": 110.0,
                        "level_offset_db": 18.0,
                        "cavitation_band": [300.0, 14.0e+3],
                    },
                }
            ],
            "receiver": {"adc": False, "ambient_noise": {"level_db": 42.0, "coherence": "isotropic"}},
            "seed": 909,
        },
    )
    cfg_pass.pop("propagation", None)
    pass_recs = run_scenario(cfg_pass, backend=HOST).records
    res = simcal.calibrate_passive_hydrophones(pass_recs, cfg_pass, f_band=(400.0, 12000.0))
    assert res.directional_source_detected
    assert res.dominant_source_bearing_deg == pytest.approx(ship_bearing_deg, abs=3.0)
    assert res.diagnostics["tdoa"]["port_starboard_ambiguous"] is True
    assert res.excess_tonal_or_ship_db > 3.0

    # 2) Active `fit_sound_speed` grid search on 4-channel slice.
    cfg_base = _base_popoto_hydro_scenario(n_elements=8, water_depth_m=35.0)
    cal_c = simcal.calibrate_hydrophones(
        popoto_8ch_hidden_records,
        cfg_base,
        channels=[0, 1, 2, 3],
        pings=3,
        bins=48,
        fit_sound_speed=True,
        sound_speed_grid=[1475.0, 1495.0, 1515.0],
        backend=HOST,
    )
    assert cal_c.fitted_sound_speed_m_s is not None
    assert cal_c.rms_residual_db < 1.6


def test_calibrate_fls_surfaces_geometry_warning_on_wrong_altitude():
    n_ranges, n_beams = 96, 32
    r_edges = np.linspace(5.0, 65.0, n_ranges + 1)
    r = 0.5 * (r_edges[:-1] + r_edges[1:])
    onset_step = 1.0 / (1.0 + np.exp(-(r - 18.0) / 0.4))
    p_true = 1.0e-5 + onset_step * 2.0 * (r / 18.0) ** (-3.0)
    frames = np.broadcast_to(p_true[None, :, None], (2, n_ranges, n_beams)).copy()
    obs = simcal.observe_tvg_corrected_frames(frames, r_edges, bins=48)

    cfg_wrong = load_scenario_config(
        "fls_120k_transit",
        {
            "fidelity": "free_field",
            "sonar_overrides": {
                "fov": {"vertical_deg": 20.0, "tilt_up_deg": -15.0},
                "array": {"count": 16, "pitch": 0.006},
                "receive": {"kind": "baseband", "sample_rate": 20000.0, "window": {"range": [4.0, 70.0]}},
            },
            "environment": {"water_depth_m": 55.0},
            "platform": {"position": [0.0, 0.0, 10.0], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
            "pings": {"count": 2, "interval": 0.5},
            "scene": [],
            "reverberation": [{"mu_db": -27.0}],
            "receiver": {"adc": False, "ambient_noise": {"level_db": 40.0}},
        },
    )
    cfg_wrong.pop("propagation", None)
    cal = simcal.calibrate_fls(obs, cfg_wrong, anchor="boundary:0", pings=2, backend=HOST)
    assert cal.geometry_warning is not None
    assert "WARNING (geometry):" in cal.report()

