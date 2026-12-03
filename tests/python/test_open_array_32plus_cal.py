"""Offline CI and regression tests for Wave 5 27/32/55-ch array calibration (`W5-1`).

Covers:
1. Committed SWellEx-96 derived artefacts:
   - `docs/calibration/open_array_32plus_swellex96.json`
   - `docs/calibration/open_array_32plus_swellex96.yaml` (strict YAML-1.1 number hygiene + SonarModel load)
   - `docs/figures/calibration/open_array_32plus_swellex96.png`
2. Synthetic byte-accurate Scripps `.sio` & truncated `.sio.gz` reader (`read_sio_array`).
3. Synthetic 32-ch bowed 2-D passive array BTR, tonal comb tracking, rank-1 projection,
   near-field `range_focus_m`, and `sinc(2fd/c)` coherence (`calibrate_passive_array_btr`).
4. Compact 16-ch active `calibrate_flank_beamspace` NNLS fit & azimuthal clutter anisotropy.
5. `tools/calibrate_open_arrays_32plus.py --help` exits 0 with zero side effects.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import yaml

import gpusonar as gs
from gpusonar import simcal_array
from gpusonar.config import _Loader
from gpusonar.sim import noise as noise_models
from gpusonar.sim import run_scenario
from gpusonar.sonar import SonarModel
from tests.python.test_yaml_numbers import numberish_strings

ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = ROOT / "tools" / "calibrate_open_arrays_32plus.py"
CAL_JSON = ROOT / "docs" / "calibration" / "open_array_32plus_swellex96.json"
CAL_YAML = ROOT / "docs" / "calibration" / "open_array_32plus_swellex96.yaml"
CAL_PNG = ROOT / "docs" / "figures" / "calibration" / "open_array_32plus_swellex96.png"
HOST = gs.core.Backend.Host


def _write_synthetic_sio(path: Path, data_ch_time: np.ndarray, *, fs_hz: float = 1500.0,
                         sl: int = 4, endian: str = ">", compress: bool = False) -> None:
    """Write a clean-room Scripps MPL `.sio` or `.sio.gz` binary file."""
    nc, n_samp = data_ch_time.shape
    samples_per_rec = 256
    rl = samples_per_rec * sl
    assert rl >= 160
    n_blocks = int(np.ceil(n_samp / samples_per_rec))
    padded = np.zeros((nc, n_blocks * samples_per_rec), dtype=np.float64)
    padded[:, :n_samp] = data_ch_time

    nr = n_blocks * nc
    ftype = 1 if sl == 4 else 2
    hdr = bytearray(rl)
    struct.pack_into(f"{endian}8I", hdr, 0, 1, nr, rl, nc, sl, ftype, n_samp, 32677)
    hdr[32:44] = b"synth_array\x00"
    struct.pack_into(f"{endian}5i", hdr, 128, 1996, 131, 23, 40, 0)
    struct.pack_into(f"{endian}f", hdr, 156, float(fs_hz))

    sample_dtype = np.dtype(f"{endian}i2" if sl == 2 else f"{endian}f4")
    raw_chunks = [bytes(hdr)]
    for b_idx in range(n_blocks):
        for ch in range(nc):
            blk = padded[ch, b_idx * samples_per_rec : (b_idx + 1) * samples_per_rec].astype(sample_dtype)
            raw_chunks.append(blk.tobytes())
    payload = b"".join(raw_chunks)
    if compress:
        path.write_bytes(gzip.compress(payload))
    else:
        path.write_bytes(payload)


def test_committed_swellex96_artefacts_valid_and_physically_consistent():
    """Checks committed artefacts, not code: the bounds read the committed JSON/YAML/PNG of a past run of the calibration
    tool on downloaded data. Only the last step runs code (the committed YAML still loads as a SonarModel); a change to
    the calibration code itself cannot make the numerical checks fail."""
    assert CAL_JSON.is_file(), f"missing {CAL_JSON}"
    assert CAL_YAML.is_file(), f"missing {CAL_YAML}"
    assert CAL_PNG.is_file(), f"missing {CAL_PNG}"

    summary = json.loads(CAL_JSON.read_text(encoding="utf-8"))
    north = summary["arrays"]["hla_north_27ch"]
    south_foc = summary["arrays"]["hla_south_28ch_focused_500m"]
    slice32 = summary["arrays"]["slice_32ch"]
    comb55 = summary["arrays"]["combined_55ch"]
    sim32 = summary["gpusonar_32ch_calibrated_sim"]
    flank_chk = summary["active_32ch_flank_beamspace_check"]

    assert north["n_channels"] == 27 and north["n_pairs"] == 351
    assert north["fs_hz"] == pytest.approx(3276.8, abs=0.2)
    gps_brg_n = summary["gps_sproul"]["midpoint_from_hla_north"]["bearing_deg"]
    brg_err = abs(((north["mvdr_bearing_deg"] - gps_brg_n + 180.0) % 360.0) - 180.0)
    assert brg_err < 8.0, f"27-ch MVDR bearing {north['mvdr_bearing_deg']} too far from GPS {gps_brg_n}"
    assert north["port_starboard_margin_db"] > 2.0
    assert len(north["detected_tones"]) >= 5
    assert north["pairwise_coherence_rms_projected"] < 0.25

    assert south_foc["n_channels"] == 28 and south_foc["n_pairs"] == 378
    assert slice32["n_channels"] == 32 and slice32["n_pairs"] == 496
    assert comb55["n_channels"] == 55 and comb55["n_pairs"] == 1485

    assert sim32["n_channels"] == 32 and sim32["n_pairs"] == 496
    sim_err = abs(((sim32["mvdr_bearing_deg"] - gps_brg_n + 180.0) % 360.0) - 180.0)
    assert sim_err < 4.0
    assert abs(sim32["spectral_level_db_1khz"] - north["spectral_level_db_1khz"]) < 3.0
    assert sim32["pairwise_coherence_rms_projected"] < 0.15

    assert flank_chk["n_channels"] == 32 and flank_chk["n_beams"] == 31
    assert flank_chk["fitted_bottom_offset_db"] == pytest.approx(flank_chk["injected_bottom_offset_db"], abs=1.2)
    assert flank_chk["fitted_noise_level_db"] == pytest.approx(flank_chk["injected_noise_level_db"], abs=2.5)
    assert flank_chk["rms_residual_db"] < 2.0

    yaml_text = CAL_YAML.read_text(encoding="utf-8")
    plain_doc = yaml.safe_load(yaml_text)
    bad_nums = list(numberish_strings(plain_doc))
    assert not bad_nums, f"YAML 1.1 number hygiene violations: {bad_nums}"
    custom_doc = yaml.load(yaml_text, Loader=_Loader)
    sonar = SonarModel.load(custom_doc["sonar"], custom_doc["sonar_overrides"])
    assert sonar.n_elements == 32

    with Image.open(CAL_PNG) as im:
        assert im.width >= 1200 and im.height >= 800


def test_read_sio_array_uncompressed_and_truncated_gzip(tmp_path):
    rng = np.random.default_rng(7)
    nc, n_samp, fs = 32, 4096, 1500.0
    sig = rng.normal(0.0, 200.0, size=(nc, n_samp))

    sio_raw = tmp_path / "test_raw.sio"
    _write_synthetic_sio(sio_raw, sig, fs_hz=fs, sl=4, endian=">", compress=False)
    x_raw, fs_raw, meta_raw = simcal_array.read_sio_array(sio_raw, max_seconds=10.0)
    assert x_raw.shape == (nc, n_samp)
    assert fs_raw == pytest.approx(fs)
    assert meta_raw["timestamp_utc"] == "1996-J131 23:40:00"
    assert np.allclose(x_raw, sig.astype(">f4"), atol=1e-3)

    # Truncated .sio.gz prefix should cleanly decode intact prefix blocks without crashing.
    sio_gz = tmp_path / "test_full.sio.gz"
    _write_synthetic_sio(sio_gz, np.round(sig), fs_hz=fs, sl=2, endian=">", compress=True)
    gz_bytes = sio_gz.read_bytes()
    sio_trunc = tmp_path / "test_trunc.sio.gz"
    sio_trunc.write_bytes(gz_bytes[: int(0.65 * len(gz_bytes))])

    x_tr, fs_tr, meta_tr = simcal_array.read_sio_array(sio_trunc, max_seconds=60.0)
    assert x_tr.shape[0] == nc and x_tr.shape[1] >= 256
    assert fs_tr == pytest.approx(fs)
    assert meta_tr["dtype"] == ">i2"


def test_passive_array_btr_32ch_bowed_and_nearfield_focus():
    rng = np.random.default_rng(123)
    m_ch = 32
    fs = 1500.0
    dur = 12.0
    n_samp = int(fs * dur)
    c_spd = 1500.0

    # Bowed 2-D horizontal array along +45 deg with 15 m bow to break port/starboard symmetry.
    s = np.linspace(0.0, 1.0, m_ch)
    th = np.radians(45.0)
    bow = 15.0 * np.sin(np.pi * s)
    pos = np.column_stack([
        220.0 * s * np.cos(th) - bow * np.sin(th),
        220.0 * s * np.sin(th) + bow * np.cos(th),
        np.full(m_ch, 200.0),
    ])
    pos_c = pos - pos.mean(axis=0, keepdims=True)

    # Isotropic diffuse noise across all 496 pairs via exact sinc(2fd/c) spectral synthesis.
    nfft_syn = 1024
    freqs_syn = np.fft.rfftfreq(nfft_syn, 1.0 / fs)
    dmat = np.linalg.norm(pos_c[:, None, :] - pos_c[None, :, :], axis=2)

    noise_x = np.zeros((m_ch, n_samp), dtype=np.float64)
    n_blk = n_samp // nfft_syn
    for b in range(n_blk):
        g = (rng.normal(size=(m_ch, len(freqs_syn))) + 1j * rng.normal(size=(m_ch, len(freqs_syn)))) / np.sqrt(2.0)
        for kf, fk in enumerate(freqs_syn):
            if fk < 30.0:
                continue
            gam = np.sinc(2.0 * fk * dmat / c_spd) + 1e-4 * np.eye(m_ch)
            l_mat = np.linalg.cholesky(gam)
            amp = (10.0 ** ((40.0 - 15.0 * np.log10(fk / 1000.0)) / 20.0)) * np.sqrt(0.5 * fs * nfft_syn)
            g[:, kf] = (l_mat @ g[:, kf]) * amp
        g[:, 0] = 0.0
        g[:, -1] = np.real(g[:, -1])
        noise_x[:, b * nfft_syn : (b + 1) * nfft_syn] = np.fft.irfft(g, n=nfft_syn, axis=1)

    # Inject a near-field multi-tone vessel at bearing -60 deg (broadside sector), range 450 m.
    true_brg_deg = -60.0
    r_src = 450.0
    u_src = np.array([np.cos(np.radians(true_brg_deg)), np.sin(np.radians(true_brg_deg)), 0.0])
    src_pt = r_src * u_src
    tau_src = (r_src - np.linalg.norm(src_pt[None, :] - pos_c, axis=1)) / c_spd
    t_arr = np.arange(n_samp, dtype=np.float64) / fs
    tones = [112.0, 163.0, 235.0, 335.0]
    sig_x = np.zeros_like(noise_x)
    for ft in tones:
        sig_x += 5000.0 * np.cos(2.0 * np.pi * ft * (t_arr[None, :] + tau_src[:, None]))

    res_foc = simcal_array.calibrate_passive_array_btr(
        noise_x + sig_x,
        fs,
        pos,
        c_spd,
        f_band=(50.0, 450.0),
        nfft=1024,
        frame_s=4.0,
        hop_s=2.0,
        levels="absolute",
        range_focus_m=r_src,
    )
    assert res_foc.n_channels == 32 and res_foc.n_pairs == 496
    err_deg = abs(((res_foc.mvdr_bearing_deg - true_brg_deg + 180.0) % 360.0) - 180.0)
    assert err_deg <= 2.0, f"focused MVDR {res_foc.mvdr_bearing_deg} vs truth {true_brg_deg}"
    assert res_foc.port_starboard_margin_db > 3.0
    assert len(res_foc.detected_tones) >= 4
    assert res_foc.pairwise_coherence_rms_projected < res_foc.pairwise_coherence_rms_raw
    assert res_foc.coherence_model == "isotropic"
    yaml_doc = yaml.safe_load(res_foc.overrides_yaml())
    assert not list(numberish_strings(yaml_doc))


def test_active_flank_beamspace_16ch_subset_and_anisotropy():
    base_cfg = {
        "name": "flank_16_beamspace_ci",
        "sonar": "flank_32",
        "fidelity": "free_field",
        "sonar_overrides": {
            "transmit": {"waveform": {"duration": 0.1}},
            "receive": {"sample_rate": 24.0e+3, "window": {"range": [200.0, 700.0]}},
        },
        "environment": {"water_depth_m": 80.0, "wind_speed_m_s": 5.0, "absorption": "none"},
        "platform": {"position": [0.0, 0.0, 30.0], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
        "pings": {"count": 2, "interval": 2.0},
        "scene": [{"type": "points", "label": "tgt", "positions": [[80.0, 450.0, 40.0]], "target_strength_db": 6.0}],
        "reverberation": [{"model": "lambert", "boundary_z": 80.0, "mu_db": -27.0}],
        "receiver": {"adc": False, "ambient_noise": {"level_db": 55.0}},
        "seed": 5,
    }
    obs_cfg = json.loads(json.dumps(base_cfg))
    obs_cfg["reverberation"][0]["mu_db"] = -22.0  # +5.0 dB offset
    obs_cfg["receiver"]["ambient_noise"]["level_db"] = 60.0  # +5.0 dB noise
    obs_cfg["seed"] = 19
    recs = run_scenario(obs_cfg, backend=HOST).records

    cal = simcal_array.calibrate_flank_beamspace(
        recs,
        base_cfg,
        channels=list(range(16)),
        n_beams=21,
        fov_deg=100.0,
        bins=20,
        oversample=2,
        pings=2,
        beamformer="farfield",
        levels="absolute",
        backend=HOST,
    )
    assert cal.n_channels == 16 and cal.n_beams == 21
    assert cal.boundaries[0]["constrained"]
    assert cal.boundaries[0]["offset_db"] == pytest.approx(5.0, abs=1.5)
    assert cal.rms_residual_db < 2.0
    assert cal.beam_spread_db >= 0.0
    assert not list(numberish_strings(yaml.safe_load(cal.overrides_yaml())))


def test_tool_help_exits_cleanly():
    env = dict(os.environ, OMP_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run([sys.executable, str(TOOL_PATH), "--help"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0
    assert "usage:" in out.stdout.lower()
