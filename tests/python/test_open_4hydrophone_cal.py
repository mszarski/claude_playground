"""Offline tests for `tools/calibrate_open_4hydrophone.py` and derived 3/4/16-hydrophone outputs.

All synthetic fixtures are built locally in `tmp_path` (zero network access, zero committed raw
datasets). Validates:
1. CLI `--help` exits `0` with zero side effects.
2. Clean-room Simrad `EK80` `.raw` `<i4sq` datagram parser (`XML0`, `FIL1`, `RAW3` multi-sector
   `complex float32` I/Q and compressed power+angle) + `ek80_pings_to_records` `PingRecord` validation.
3. Strict YAML-1.1 number hygiene (`no malformed e3 strings`) on
   `docs/calibration/open_4hydrophone_watermark_uacr.yaml`.
4. Committed real-data calibration metrics in `docs/calibration/open_4hydrophone_watermark_uacr.json`
   and 4-panel figure `docs/figures/calibration/open_4hydrophone_watermark_uacr.png`.
"""

from __future__ import annotations

import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

import gpusonar as gs
from gpusonar import recon, simcal
from tests.python.test_yaml_numbers import numberish_strings

ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = ROOT / "tools" / "calibrate_open_4hydrophone.py"
JSON_PATH = ROOT / "docs" / "calibration" / "open_4hydrophone_watermark_uacr.json"
YAML_PATH = ROOT / "docs" / "calibration" / "open_4hydrophone_watermark_uacr.yaml"
PNG_PATH = ROOT / "docs" / "figures" / "calibration" / "open_4hydrophone_watermark_uacr.png"


def _load_tool_module():
    spec = importlib.util.spec_from_file_location("calibrate_open_4hydrophone", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _pack_ek80_datagram(dg_type: bytes, payload: bytes, filetime: int = 132000000000000000) -> bytes:
    assert len(dg_type) == 4
    dg_size = 12 + len(payload)
    return struct.pack("<i4sq", dg_size, dg_type, filetime) + payload + struct.pack("<i", dg_size)


def _pack_xml0(xml_text: str) -> bytes:
    return _pack_ek80_datagram(b"XML0", xml_text.encode("utf-8") + b"\x00")


def _pack_fil1(stage: int, dec_factor: int, coefs_c8: np.ndarray, channel_id: str = "SIM_EK80") -> bytes:
    ch_bytes = channel_id.encode("ascii")[:128].ljust(128, b"\x00")
    hdr = struct.pack("<hh", stage, 0) + ch_bytes + struct.pack("<hh", len(coefs_c8), dec_factor)
    return _pack_ek80_datagram(b"FIL1", hdr + np.ascontiguousarray(coefs_c8, dtype="<c8").tobytes())


def _pack_raw3_complex(samples_c64: np.ndarray, channel_id: str = "SIM_EK80") -> bytes:
    """Pack `[n_sectors, n_samples]` complex64 samples into a Simrad RAW3 datagram."""
    n_sec, count = samples_c64.shape
    ch_bytes = channel_id.encode("ascii")[:128].ljust(128, b"\x00")
    dtype_code = (n_sec << 8) | 0x08
    hdr = ch_bytes + struct.pack("<hhii", dtype_code, 0, 0, count)
    interleaved = np.ascontiguousarray(samples_c64.T, dtype="<c8").tobytes()
    return _pack_ek80_datagram(b"RAW3", hdr + interleaved)


def _pack_raw3_power_angle(power_db: np.ndarray, along_deg: np.ndarray, athwart_deg: np.ndarray,
                           angle_sens: float = 20.0, channel_id: str = "SIM_EK80") -> bytes:
    count = len(power_db)
    ch_bytes = channel_id.encode("ascii")[:128].ljust(128, b"\x00")
    dtype_code = 0x0003
    hdr = ch_bytes + struct.pack("<hhii", dtype_code, 0, 0, count)
    step_db = 10.0 * np.log10(2.0) / 256.0
    pwr_i16 = np.round(power_db / step_db).astype("<i2")
    scale_ang = angle_sens * 128.0 / 180.0
    ang_i8 = np.column_stack([
        np.clip(np.round(athwart_deg * scale_ang), -127, 127),
        np.clip(np.round(along_deg * scale_ang), -127, 127),
    ]).astype("<i1")
    return _pack_ek80_datagram(b"RAW3", hdr + pwr_i16.tobytes() + ang_i8.tobytes())


def test_cli_help_zero_side_effects(tmp_path):
    ghost_dir = tmp_path / "should_not_exist"
    proc = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "calibrate_open_4hydrophone.py" in proc.stdout or "--fetch-and-run" in proc.stdout
    assert not ghost_dir.exists()


def test_synthetic_ek80_raw_parser_and_records(tmp_path):
    mod = _load_tool_module()

    fs = 125000.0
    f0, f1 = 185000.0, 255000.0
    dur = 0.001024
    c = 1480.0
    n_samples = 2048
    n_sectors = 3
    demod_hz = 250000.0

    # Stage-1 FIR centered at +220 kHz out of 1.5 MHz ADC (dec=6 -> 250 kHz, stage-2 dec=2 -> 125 kHz).
    n_taps1 = 63
    k1 = np.arange(n_taps1) - (n_taps1 - 1) / 2.0
    c1 = (np.sinc(0.05 * k1) * np.exp(1j * 2.0 * np.pi * (220000.0 / 1.5e6) * k1)).astype(np.complex64)
    c2 = np.sinc(0.2 * (np.arange(31) - 15.0)).astype(np.complex64)

    cfg_xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<Configuration><Transceivers><Transceiver><Channels>'
        '<Channel ChannelID="SYNTH-ES200-3S">'
        '<Transducer TransducerName="ES200-7CDK-Split" Frequency="200000" '
        'BeamWidthAlongship="7" BeamWidthAthwartship="7" '
        'AngleSensitivityAlongship="26" AngleSensitivityAthwartship="26" EquivalentBeamAngle="-21" />'
        '</Channel></Channels></Transceiver></Transceivers></Configuration>'
    )
    env_xml = f'<?xml version="1.0" encoding="utf-8"?><Environment Depth="6.5" SoundSpeed="{c}" />'
    par_xml = (
        f'<?xml version="1.0" encoding="utf-8"?><Parameter>'
        f'<Channel ChannelID="SYNTH-ES200-3S" PulseForm="1" FrequencyStart="{f0}" FrequencyEnd="{f1}" '
        f'PulseDuration="{dur}" SampleInterval="{1.0/fs}" TransmitPower="75" Slope="0.05" />'
        f'</Parameter>'
    )

    # Synthesize 3-sector baseband echo at range 9.0 m (t_echo = 2*9/c).
    t = np.arange(n_samples, dtype=np.float64) / fs
    t_echo = 2.0 * 9.0 / c
    u = t - t_echo
    in_p = (u >= 0.0) & (u <= dur)
    k_rate = (f1 - f0) / dur
    phase_cycles = (f0 + 0.5 * k_rate * np.where(in_p, u, 0.0)) * np.where(in_p, u, 0.0) - demod_hz * np.where(in_p, u, 0.0)
    rng = np.random.default_rng(5)
    echo = np.where(in_p, np.exp(1j * 2.0 * np.pi * phase_cycles), 0.0)
    pings_blobs = []
    for _ in range(4):
        noise = 0.01 * (rng.standard_normal((n_sectors, n_samples)) + 1j * rng.standard_normal((n_sectors, n_samples)))
        sig = (echo[None, :] + noise).astype(np.complex64)
        pings_blobs.append(_pack_raw3_complex(sig, channel_id="SYNTH-ES200-3S"))

    raw_path = tmp_path / "synth_ek80.raw"
    raw_path.write_bytes(
        _pack_xml0(cfg_xml)
        + _pack_xml0(env_xml)
        + _pack_fil1(1, 6, c1, "SYNTH-ES200-3S")
        + _pack_fil1(2, 2, c2, "SYNTH-ES200-3S")
        + _pack_xml0(par_xml)
        + b"".join(pings_blobs)
    )

    parsed = mod.parse_ek80_raw(raw_path, max_pings=4)
    assert parsed.is_complex is True
    assert parsed.n_sectors == 3
    assert len(parsed.pings) == 4
    assert parsed.sound_speed_m_s == pytest.approx(c)
    assert parsed.sample_rate_hz == pytest.approx(fs)
    assert parsed.demod_frequency_hz == pytest.approx(250000.0)
    assert len(parsed.fil1_stages) == 2

    records = mod.ek80_pings_to_records(parsed, sonar_depth_m=6.5, water_depth_m=20.0)
    assert len(records) == 4
    for rec in records:
        rep = gs.core.validate(rec)
        assert rep.ok, f"PingRecord validation failed: {[(i.field, i.message) for i in rep.issues]}"
        assert rec.samples.n_channels == 3

    # Pulse-compress and verify the echo compresses right at 9.0 m on all 3 split-beam sectors.
    comp = [r.copy() for r in records]
    recon.prepare(comp, compress=True, backend=gs.core.Backend.Host)
    pwr = np.mean(np.abs(np.stack([np.asarray(r.samples.array) for r in comp], axis=0)) ** 2, axis=(0, 1))
    r_vec = 0.5 * c * (comp[0].samples.start_time + np.arange(len(pwr)) / comp[0].samples.sample_rate)
    r_peak = float(r_vec[int(np.argmax(pwr))])
    assert r_peak == pytest.approx(9.0, abs=0.25)

    # Also test compressed power+angle RAW3 decoding mode.
    pa_path = tmp_path / "synth_pa.raw"
    pwr_in = np.linspace(-40.0, -70.0, 64)
    al_in = np.full(64, 1.5)
    at_in = np.full(64, -2.0)
    pa_path.write_bytes(
        _pack_xml0(cfg_xml) + _pack_xml0(env_xml) + _pack_xml0(par_xml)
        + _pack_raw3_power_angle(pwr_in, al_in, at_in, angle_sens=26.0)
    )
    parsed_pa = mod.parse_ek80_raw(pa_path, max_pings=2)
    assert parsed_pa.is_complex is False
    assert parsed_pa.pings[0].shape == (1, 64)
    assert np.allclose(10.0 * np.log10(parsed_pa.pings[0][0]), pwr_in, atol=0.1)
    assert parsed_pa.angles_along_deg is not None
    assert np.allclose(parsed_pa.angles_along_deg[0], al_in, atol=0.1)


def test_real_calibration_outputs_yaml_json_and_figure():
    """Checks committed artefacts, not code: every bound here reads the committed JSON/YAML/PNG of a past run of the
    calibration tool on downloaded data; no code under python/ or tools/ runs, so a code change cannot make it fail."""
    assert JSON_PATH.is_file(), f"missing {JSON_PATH}"
    assert YAML_PATH.is_file(), f"missing {YAML_PATH}"
    assert PNG_PATH.is_file() and PNG_PATH.stat().st_size > 10000, f"missing/empty {PNG_PATH}"

    # 1. Strict YAML-1.1 float check (no string-parsed bare e3 exponents).
    yaml_text = YAML_PATH.read_text(encoding="utf-8")
    yaml_doc = yaml.safe_load(yaml_text)
    bad = list(numberish_strings(yaml_doc))
    assert not bad, f"YAML contains string-parsed scientific numbers: {bad}"
    for key in (
        "ek80_cal_target_overrides",
        "watermark_bch1_4ch_overrides",
        "watermark_kau1_4ch_overrides",
        "watermark_kau1_16ch_overrides",
        "uacr_space08_purple5_4ch_overrides",
        "passive_noise_4ch_summary",
    ):
        assert key in yaml_doc

    # 2. JSON real-data calibration metrics verification.
    doc = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert doc["peak_rss_mb"] < 1200.0

    # Part 1: EK80 real monostatic short-range split-beam
    ek_cal = doc["part1_ek80_monostatic_split_beam"]["ek80_cal_target"]
    assert ek_cal["n_channels"] == 3
    assert ek_cal["calibrated_rms_db"] < ek_cal["uncalibrated_rms_db"]
    assert ek_cal["geometry_warning"] is None
    assert 6.0 <= ek_cal["sphere_range_m"] <= 11.0
    assert ek_cal["sphere_snr_db"] > 20.0
    assert all(c > 0.95 for c in ek_cal["sphere_sector_coherence"])

    ek_pol = doc["part1_ek80_monostatic_split_beam"]["ek80_polarfront"]
    assert ek_pol["n_channels"] == 3
    assert ek_pol["calibrated_rms_db"] < ek_pol["uncalibrated_rms_db"]

    # Part 2: Watermark BCH1 (4 ch), KAU1 (4 ch & 16 ch), UACR SPACE'08 purple_5 (4 ch)
    p2 = doc["part2_active_hydrophone_soundings"]
    assert p2["watermark_bch1_4ch"]["n_channels"] == 4
    assert p2["watermark_bch1_4ch"]["calibrated_rms_db"] < p2["watermark_bch1_4ch"]["uncalibrated_rms_db"]
    assert p2["watermark_bch1_4ch"]["calibrated_rms_db"] < 3.5

    assert p2["watermark_kau1_4ch"]["n_channels"] == 4
    assert p2["watermark_kau1_4ch"]["calibrated_rms_db"] < p2["watermark_kau1_4ch"]["uncalibrated_rms_db"]

    assert p2["watermark_kau1_16ch"]["n_channels"] == 16
    assert p2["watermark_kau1_16ch"]["calibrated_rms_db"] < p2["watermark_kau1_16ch"]["uncalibrated_rms_db"]

    assert p2["uacr_space08_purple5_4ch"]["n_channels"] == 4
    assert p2["uacr_space08_purple5_4ch"]["calibrated_rms_db"] < p2["uacr_space08_purple5_4ch"]["uncalibrated_rms_db"]

    # Part 3: Passive UACR real ocean noise (4 channels, 6 pairs)
    p3 = doc["part3_passive_ocean_noise_4ch"]
    for key in ("purple_noise_1", "blue_noise"):
        assert p3[key]["n_channels"] == 4
        assert p3[key]["n_pairs"] == 6
        assert len(p3[key]["pairs"]) == 6
        assert p3[key]["rms_residual_db"] < 2.0
