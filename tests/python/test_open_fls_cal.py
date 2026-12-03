"""Offline unit, physics, and committed-artifact tests for multi-frequency open FLS calibration.

Covers `python/gpusonar/fls_open_cal.py`, `tools/calibrate_open_fls.py`, and the committed
artifacts (`docs/calibration/open_fls_multifreq_oculus_aris.{json,yaml}` and
`docs/figures/calibration/open_fls_multifreq_oculus_aris.png`) with zero network access.
"""

from __future__ import annotations

import io
import json
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

import gpusonar as gs
from gpusonar import fls_open_cal as foc
from gpusonar import recon
from gpusonar.sim import run_scenario
from tests.python.test_yaml_numbers import numberish_strings

ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = ROOT / "tools" / "calibrate_open_fls.py"
OUT_JSON = ROOT / "docs" / "calibration" / "open_fls_multifreq_oculus_aris.json"
OUT_YAML = ROOT / "docs" / "calibration" / "open_fls_multifreq_oculus_aris.yaml"
OUT_PNG = ROOT / "docs" / "figures" / "calibration" / "open_fls_multifreq_oculus_aris.png"
HOST = gs.core.Backend.Host


def _pack_oculus_v1_ping(
    amp_u8: np.ndarray,
    bearings_deg: np.ndarray,
    *,
    ping_id: int = 1,
    freq_hz: float = 750000.0,
    sound_speed: float = 1498.0,
    range_res_m: float = 0.02,
) -> bytes:
    n_ranges, n_beams = amp_u8.shape
    bearing_off = 122
    img_off = bearing_off + 2 * n_beams
    img_size = n_ranges * n_beams
    msg_size = img_off + img_size
    buf = bytearray(msg_size)
    struct.pack_into("<HHHHHIH", buf, 0, 0x4F53, 0, 0, 0x0023, 1, msg_size - 16, 0)
    buf[19] = 255
    buf[20] = 0
    struct.pack_into("<d", buf, 37, sound_speed)
    struct.pack_into("<IIddddI", buf, 53, ping_id, 0, freq_hz, 20.0, 0.0, sound_speed, 0)
    buf[97] = 0  # uint8
    struct.pack_into("<dHHIII", buf, 98, range_res_m, n_ranges, n_beams, img_off, img_size, msg_size)
    b_i16 = np.round(bearings_deg * 100.0).astype("<i2")
    buf[bearing_off:img_off] = b_i16.tobytes()
    buf[img_off:msg_size] = np.ascontiguousarray(amp_u8, dtype=np.uint8).tobytes()
    return bytes(buf)


def _pack_oculus_v2_ping_u16(
    amp_u16: np.ndarray,
    bearings_deg: np.ndarray,
    *,
    ping_id: int = 10,
    freq_hz: float = 2100000.0,
    sound_speed: float = 1498.0,
    range_res_m: float = 0.015,
) -> bytes:
    n_ranges, n_beams = amp_u16.shape
    bearing_off = 202
    img_off = bearing_off + 2 * n_beams
    img_size = n_ranges * n_beams * 2
    msg_size = img_off + img_size
    buf = bytearray(msg_size)
    struct.pack_into("<HHHHHIH", buf, 0, 0x4F53, 0, 0, 0x0023, 2, msg_size - 16, 0)
    buf[19] = 255
    buf[20] = 0
    struct.pack_into("<d", buf, 37, sound_speed)
    struct.pack_into("<IIdddddddd", buf, 89, ping_id, 0, freq_hz, 20.0, 0.0, 0.0, 0.0, 0.0, sound_speed, 0)
    buf[161] = 1  # uint16
    struct.pack_into("<dHH", buf, 162, range_res_m, n_ranges, n_beams)
    struct.pack_into("<III", buf, 190, img_off, img_size, msg_size)
    b_i16 = np.round(bearings_deg * 100.0).astype("<i2")
    buf[bearing_off:img_off] = b_i16.tobytes()
    buf[img_off:msg_size] = np.ascontiguousarray(amp_u16, dtype="<u2").tobytes()
    return bytes(buf)


class _CountingStream(io.RawIOBase):
    def __init__(self, data: bytes) -> None:
        self._buf = data
        self._pos = 0
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def read(self, n: int = -1) -> bytes:
        if self._pos >= len(self._buf):
            return b""
        if n < 0:
            n = len(self._buf) - self._pos
        out = self._buf[self._pos : self._pos + n]
        self._pos += len(out)
        self.bytes_read += len(out)
        return out


def test_stream_extract_zip_aborts_before_srv8_video(tmp_path):
    # Build nested Oculus.zip (stored) inside outer Zenodo-style archive followed by large SRV8.zip
    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w", compression=zipfile.ZIP_STORED) as inner:
        inner.writestr("Oculus/Oculus_A.oculus", b"OCULUS_A_PAYLOAD")
        inner.writestr("Oculus/Oculus_B.oculus", b"OCULUS_B_PAYLOAD")
    inner_bytes = inner_buf.getvalue()

    outer_buf = io.BytesIO()
    with zipfile.ZipFile(outer_buf, "w", compression=zipfile.ZIP_STORED) as outer:
        outer.writestr("Data/Oculus.zip", inner_bytes)
        outer.writestr("Data/measurements.xlsx", b"XLSX_BYTES", compress_type=zipfile.ZIP_DEFLATED)
        outer.writestr("Data/SRV8.zip", b"\xaa" * (512 * 1024))
    archive_bytes = outer_buf.getvalue()

    stream = _CountingStream(archive_bytes)
    out_dir = tmp_path / "extracted"
    got = foc.stream_extract_zip_entries(
        stream,
        ["Oculus_A.oculus", "measurements.xlsx"],
        out_dir,
    )
    names = sorted(p.name for p in got)
    assert names == ["Oculus_A.oculus", "measurements.xlsx"]
    assert (out_dir / "Oculus_A.oculus").read_bytes() == b"OCULUS_A_PAYLOAD"
    assert (out_dir / "measurements.xlsx").read_bytes() == b"XLSX_BYTES"
    # Must stop immediately after measurements.xlsx, never reading the 512 KB SRV8.zip tail
    assert stream.bytes_read < len(archive_bytes) - 400 * 1024


def test_scan_real_oculus_log_v1_v2_and_uniform_subsampling(tmp_path):
    n_r, n_b = 48, 32
    bearings = np.linspace(-60.0, 60.0, n_b)
    rng = np.random.default_rng(12)

    # 10-ping v1 log preceded by non-ping 0x01 header packet
    non_ping = struct.pack("<HHHHHIH", 0x4F53, 0, 0, 0x0001, 1, 8, 0) + b"\x00" * 8
    packets_v1 = [non_ping]
    for k in range(10):
        amp = rng.integers(10, 200, size=(n_r, n_b), dtype=np.uint8)
        packets_v1.append(_pack_oculus_v1_ping(amp, bearings, ping_id=100 + k, freq_hz=749000.0))
    p_v1 = tmp_path / "test_v1.oculus"
    p_v1.write_bytes(b"".join(packets_v1))

    scan_v1 = foc.scan_real_oculus_log(p_v1, max_pings=4, sample_mode="uniform")
    assert scan_v1.total_pings_in_file == 10
    assert scan_v1.intensity.shape == (4, n_r, n_b)
    assert scan_v1.frequency_hz == pytest.approx(749000.0)
    assert scan_v1.msg_version == 1
    assert scan_v1.ping_ids == [100, 103, 106, 109]
    assert np.allclose(scan_v1.bearings_deg, bearings, atol=0.02)

    # 3-ping v2 uint16 log at 2.1 MHz
    packets_v2 = [
        _pack_oculus_v2_ping_u16(
            rng.integers(500, 40000, size=(n_r, n_b), dtype=np.uint16),
            np.linspace(-30.0, 30.0, n_b),
            ping_id=200 + k,
            freq_hz=2098880.0,
        )
        for k in range(3)
    ]
    p_v2 = tmp_path / "test_v2.oculus"
    p_v2.write_bytes(b"".join(packets_v2))
    scan_v2 = foc.scan_real_oculus_log(p_v2, max_pings=40)
    assert scan_v2.msg_version == 2
    assert scan_v2.sample_bits == 16
    assert scan_v2.frequency_hz == pytest.approx(2098880.0)
    assert scan_v2.intensity.shape == (3, n_r, n_b)


def test_measure_fls_target_and_profile_reduces_rms_and_shows_beam_broadening(tmp_path):
    # Synthesize a realistic freshwater pool Oculus log with bottom/surface reverb + 10.5 cm target + 40 log10(r) TVG
    cfg = foc.build_oculus_pool_scenario(
        750000.0, r_min_m=1.0, r_max_m=7.5, fov_deg=120.0, sound_speed_m_s=1498.0, n_elements=32
    )
    cfg_truth = dict(cfg)
    cfg_truth["pings"] = {"count": 2, "interval": 0.1}
    cfg_truth["reverberation"] = [
        {"boundary_z": 2.5, "model": "lambert", "mu_db": -16.0},
        {"boundary_z": 0.0, "model": "chapman_harris"},
    ]
    cfg_truth["scene"] = [
        {
            "type": "cylinder",
            "label": "short_bar",
            "start": [5.5, -0.0525, 1.0],
            "end": [5.5, 0.0525, 1.0],
            "radius": 0.02,
            "density": 8000.0,
            "mu_db": -6.0,
        }
    ]
    cfg_truth["receiver"] = {"adc": False, "ambient_noise": {"level_db": 70.0}}
    recs = run_scenario(cfg_truth, backend=HOST).records

    dr = 0.045
    r_grid = (np.arange(160, dtype=np.float64) + 0.5) * dr
    b_deg = np.linspace(-60.0, 60.0, 96)
    frames = []
    for rec in recs:
        img = recon.fan_image([rec], r_grid, np.radians(b_deg), interp="linear", window="hann", backend=HOST)
        pwr = np.abs(img.image) ** 2
        # Bake firmware 40*log10(r) TVG into the exported log
        pwr_tvg = pwr * np.power(r_grid, 4.0)[:, None]
        frames.append(pwr_tvg)
    frames_arr = np.stack(frames, axis=0)
    amp = np.sqrt(np.maximum(frames_arr / np.max(frames_arr), 0.0))
    amp_u16 = np.round(np.clip(amp, 0.0, 1.0) * 65535.0).astype(np.uint16)

    oc_path = tmp_path / "sim_pool_750k.oculus"
    oc_path.write_bytes(
        b"".join(
            _pack_oculus_v2_ping_u16(amp_u16[k], b_deg, ping_id=k, freq_hz=750000.0, range_res_m=dr)
            for k in range(len(recs))
        )
    )

    scan = foc.scan_real_oculus_log(oc_path, max_pings=40)
    res = foc.measure_fls_target_and_profile(
        scan, target_range_m=5.5, r_min_m=1.4, bins=24, pings_sim=1, scenario_cfg=cfg, compare_sim=False, backend=HOST
    )
    assert res["calibrated_rms_db"] < res["uncalibrated_rms_db"]
    assert res["calibrated_rms_db"] < 3.5
    assert res["undo_tvg_spreading"] == 40.0
    assert res["real_target_metrics"]["n_detections_center"] >= 1

    # Verify multi-frequency beamwidth broadening in gpusonar target simulator:
    # 750 kHz (1.0 deg) broadens a 10.5 cm target at 5 m more than 3.0 MHz (0.4 deg), and outer pan >= center!
    sim_750_c = foc.simulate_fls_target_extent_and_snr(750000.0, 0.105, 5.0, 0.0, backend=HOST)
    sim_750_o = foc.simulate_fls_target_extent_and_snr(750000.0, 0.105, 5.0, 36.0, backend=HOST)
    sim_3000_c = foc.simulate_fls_target_extent_and_snr(3000000.0, 0.105, 5.0, 0.0, backend=HOST)
    assert sim_750_c["apparent_width_m"] > sim_3000_c["apparent_width_m"]
    assert sim_750_o["apparent_width_m"] >= sim_750_c["apparent_width_m"]


def test_aris_hdf5_contrast_analysis(tmp_path):
    h5_path = tmp_path / "aris_synth.hdf5"
    rng = np.random.default_rng(9)
    imgs = np.full((6, 96, 96, 1), 0.35, dtype=np.float32) + rng.normal(0.0, 0.02, (6, 96, 96, 1)).astype(np.float32)
    imgs[:4, 30:40, 40:55, 0] = 0.85   # bright target highlight
    imgs[:4, 42:86, 38:58, 0] = 0.15   # acoustic shadow (> 9% of pixels so 5th percentile lands in shadow)
    imgs = np.clip(imgs, 0.0, 1.0)
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("class_names", data=np.array([b"box", b"background"]))
        f.create_dataset("x_test", data=imgs)
        f.create_dataset("y_test", data=np.array([0, 0, 0, 0, 1, 1], dtype=np.int64))

    stats = foc.analyze_aris_hdf5_dataset(h5_path, display_db_span=60.0, split="x_test")
    assert stats["mean_highlight_above_bg_db"] > 25.0
    assert stats["mean_shadow_below_bg_db"] > 8.0
    assert stats["mean_highlight_to_shadow_db"] > 35.0


def test_cli_help_and_committed_artifacts():
    """Checks committed artefacts, not code: apart from the tool's `--help` exit, every bound reads the committed
    JSON/YAML/PNG of a past run on downloaded data; a change to the calibration code cannot make them fail."""
    proc = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "calibrate_open_fls.py" in proc.stdout

    assert OUT_JSON.is_file(), f"missing {OUT_JSON}"
    assert OUT_YAML.is_file(), f"missing {OUT_YAML}"
    assert OUT_PNG.is_file() and OUT_PNG.stat().st_size > 50_000, f"missing or tiny {OUT_PNG}"
    assert OUT_PNG.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    doc_json = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    bands = doc_json["oculus_band_summary"]
    for band in ("750 kHz", "1.2 MHz", "2.1 MHz", "3.0 MHz"):
        assert band in bands
        assert bands[band]["mean_calibrated_rms_db"] <= bands[band]["mean_uncalibrated_rms_db"]

    aris = doc_json["aris_3mhz_calibration"]
    assert aris["watertank_real"]["mean_highlight_to_shadow_db"] > 20.0
    assert aris["turntable_real"]["mean_highlight_to_shadow_db"] > 20.0
    assert aris["calibrated_mesh_bvh_sim"]["calibrated_mean_hi_to_shadow_db"] > 10.0

    # Strict YAML 1.1 number check under plain yaml.safe_load
    doc_yaml = yaml.safe_load(OUT_YAML.read_text(encoding="utf-8"))
    bad = list(numberish_strings(doc_yaml))
    assert not bad, f"YAML contains string-parsed exponents: {bad}"
