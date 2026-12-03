#!/usr/bin/env python3
"""End-to-end active & passive calibration on real open 3/4/16-hydrophone datasets:

1. Simrad EK80 real monostatic short-range split-beam `.raw` logs (`Zenodo 14617117` / `7463348`, CC0):
   - Clean-room `<i4sq` datagram parser (`XML0` Configuration/Environment/Parameter, `FIL1`, `RAW3`).
   - Extracts `18` real monostatic pings across `3` split-beam receive sectors (`ES200-7CDK-Split`),
     runs `simcal.calibrate_hydrophones`, and measures uncalibrated vs calibrated `rms_residual_db`
     and split-beam sector coherence on calibration sphere and Polar Front echoes.
2. FFI Watermark (`BCH1` 4-ch `35 kHz`, `KAU1` 4-ch vs 16-ch `4-8 kHz` Popoto band) +
   UACR `SPACE'08` (`purple_5.mat` 4-ch slice, `12.5 kHz`, `15 m` water):
   - Replays `33-37 kHz` LFM (`BCH1`), `4.2-6.0 kHz` Popoto HFM (`KAU1`), and `10-15 kHz` LFM (`purple_5`)
     with real UACR multi-channel ocean ambient noise, runs `simcal.calibrate_hydrophones`, and
     records uncalibrated vs calibrated `rms_residual_db`, multipath arrival bounces, and pairwise coherence.
3. UACR multi-channel real ocean ambient noise (`purple_noise_1.mat` & `blue_noise.mat`, 4 channels):
   - Runs `simcal.calibrate_passive_hydrophones` on 4 hydrophones, reporting spectral level @ 1 kHz,
     spectral slope, PSD RMS residual, coherence model fit, and all 6 pairwise coherences.

Usage:
    PATH="/home/antigravity/venv/bin:$PATH" PYTHONPATH=python OMP_NUM_THREADS=1 \\
        python3 tools/calibrate_open_4hydrophone.py --fetch-and-run --work-dir /tmp/open_data_cal/w5_h4
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import shutil
import struct
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import resample_poly

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


ZENODO_UA = "curl/8.5.0"
DEFAULT_JSON = REPO_ROOT / "docs" / "calibration" / "open_4hydrophone_watermark_uacr.json"
DEFAULT_YAML = REPO_ROOT / "docs" / "calibration" / "open_4hydrophone_watermark_uacr.yaml"
DEFAULT_PLOT = REPO_ROOT / "docs" / "figures" / "calibration" / "open_4hydrophone_watermark_uacr.png"

EK80_CAL_ZIP_URL = "https://zenodo.org/records/14617117/files/2022-03_cal.zip?download=1"
EK80_POLARFRONT_URL = (
    "https://zenodo.org/records/7463348/files/"
    "Mission%20Plan%20ES200-7CDK-split-PolarFront-Phase0-D20210516-T213719-1.raw?download=1"
)
WATERMARK_ZIP_URL = (
    "https://www.ffi.no/en/research/watermark/_/attachment/download/"
    "cc46828f-0078-46a1-bf77-8cee63b50056:f3b02654a06b2405fa042a5d0a05ce1b77305e40/WatermarkV1.zip"
)
UACR_BASE_URL = "https://zenodo.org/api/records/21287414/files"


# =================================================================================================
# Memory tracking & download helpers
# =================================================================================================

def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _download_file(url: str, dst: Path, *, user_agent: str = ZENODO_UA) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=180.0) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.replace(dst)


def ensure_datasets(work_dir: Path, *, fetch: bool = True) -> dict[str, Path]:
    """Ensure all required real open datasets are present in `work_dir` (reusing cached files)."""
    work_dir.mkdir(parents=True, exist_ok=True)

    ek80_cal = work_dir / "ek80_cal_target.raw"
    ek80_pol = work_dir / "ek80_polarfront.raw"
    bch1_dir = work_dir / "BCH1"
    kau1_dir = work_dir / "KAU1"
    purple_5 = work_dir / "purple_5.mat"
    purple_noise_1 = work_dir / "purple_noise_1.mat"
    blue_noise = work_dir / "blue_noise.mat"

    if not ek80_cal.exists() or ek80_cal.stat().st_size == 0:
        if not fetch:
            raise FileNotFoundError(f"missing {ek80_cal}")
        cal_zip = work_dir / "2022-03_cal.zip"
        if not cal_zip.exists():
            print(f"[fetch] downloading EK80 calibration archive -> {cal_zip.name}")
            _download_file(EK80_CAL_ZIP_URL, cal_zip)
        with zipfile.ZipFile(cal_zip, "r") as zf:
            raw_members = sorted(n for n in zf.namelist() if n.lower().endswith(".raw"))
            if not raw_members:
                raise RuntimeError(f"no .raw file found inside {cal_zip}")
            with zf.open(raw_members[0]) as src, open(ek80_cal, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
        cal_zip.unlink(missing_ok=True)

    if not ek80_pol.exists() or ek80_pol.stat().st_size == 0:
        if not fetch:
            raise FileNotFoundError(f"missing {ek80_pol}")
        print(f"[fetch] downloading EK80 Polar Front .raw -> {ek80_pol.name}")
        _download_file(EK80_POLARFRONT_URL, ek80_pol)

    need_bch = len(list(bch1_dir.glob("BCH1_*.mat"))) < 4
    need_kau = len(list(kau1_dir.glob("KAU1_*.mat"))) < 16
    if need_bch or need_kau:
        if not fetch:
            raise FileNotFoundError(f"missing Watermark BCH1/KAU1 under {work_dir}")
        wm_zip = work_dir / "WatermarkV1.zip"
        if not wm_zip.exists():
            print(f"[fetch] downloading WatermarkV1.zip -> {wm_zip.name}")
            _download_file(WATERMARK_ZIP_URL, wm_zip, user_agent="Mozilla/5.0 (research client)")
        bch1_dir.mkdir(parents=True, exist_ok=True)
        kau1_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(wm_zip, "r") as zf:
            for member in zf.namelist():
                if member.startswith("Watermark/input/channels/BCH1/mat/") and member.endswith(".mat"):
                    out_f = bch1_dir / Path(member).name
                    with zf.open(member) as src, open(out_f, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=1 << 20)
                elif member.startswith("Watermark/input/channels/KAU1/mat/") and member.endswith(".mat"):
                    out_f = kau1_dir / Path(member).name
                    with zf.open(member) as src, open(out_f, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=1 << 20)
        wm_zip.unlink(missing_ok=True)

    for fname, dst in (
        ("purple_5.mat", purple_5),
        ("purple_noise_1.mat", purple_noise_1),
        ("blue_noise.mat", blue_noise),
    ):
        if not dst.exists() or dst.stat().st_size == 0:
            if not fetch:
                raise FileNotFoundError(f"missing {dst}")
            print(f"[fetch] downloading UACR {fname}")
            _download_file(f"{UACR_BASE_URL}/{fname}/content", dst)

    return {
        "ek80_cal": ek80_cal,
        "ek80_polarfront": ek80_pol,
        "bch1": bch1_dir,
        "kau1": kau1_dir,
        "purple_5": purple_5,
        "purple_noise_1": purple_noise_1,
        "blue_noise": blue_noise,
    }


# =================================================================================================
# Clean-room Simrad EK80 `.raw` datagram parser
# =================================================================================================

@dataclass
class Ek80ParsedData:
    """Decoded Simrad EK80 `.raw` configuration, filter chain, and multi-sector pings."""
    pings: list[np.ndarray]          # each [n_sectors, n_samples] complex64 or float32 power
    is_complex: bool
    n_sectors: int
    sample_rate_hz: float
    center_frequency_hz: float
    demod_frequency_hz: float
    f_start_hz: float
    f_stop_hz: float
    pulse_duration_s: float
    sound_speed_m_s: float
    environment_depth_m: float
    beamwidth_along_deg: float
    beamwidth_athwart_deg: float
    angle_sensitivity_along: float
    angle_sensitivity_athwart: float
    equivalent_beam_angle_db: float
    transmit_power_w: float
    slope: float
    channel_id: str
    transducer_name: str
    beam_type: int
    fil1_stages: list[dict]
    angles_along_deg: list[np.ndarray] | None = None
    angles_athwart_deg: list[np.ndarray] | None = None


def parse_ek80_raw(path: str | Path, *, max_pings: int = 20) -> Ek80ParsedData:
    """Clean-room Simrad EK80 `.raw` parser using `<i4sq` datagram framing.

    Parses:
    - `XML0`: `<Configuration>` (transducer beamwidths, angle sensitivity, nominal frequency),
      `<Environment>` (`SoundSpeed`, `Depth`), and `<Parameter>` (`FrequencyStart`, `FrequencyEnd`,
      `PulseDuration`, `SampleInterval`, `TransmitPower`, `Slope`).
    - `FIL1`: WBT complex FIR decimation stages (`stage`, `decimation_factor`, `n_coef`, complex64 taps)
      used to infer the exact Nyquist-aliased baseband demodulation frequency (`demod_frequency_hz`).
    - `RAW3`: multi-sector `complex float32` I/Q (`datatype & 0x08`, `n_sectors = datatype >> 8`)
      or compressed power/angle (`datatype & 0x03`).
    """
    data = Path(path).read_bytes()
    n_bytes = len(data)
    pos = 0

    cfg_attr: dict[str, str] = {}
    env_attr: dict[str, str] = {}
    param_attr: dict[str, str] = {}
    fil1_stages: list[dict] = []
    seen_stages: set[int] = set()
    stage1_peak_hz: float | None = None
    total_decimation = 1

    pings: list[np.ndarray] = []
    angles_along: list[np.ndarray] = []
    angles_athwart: list[np.ndarray] = []
    is_complex_out = True
    n_sectors_out = 0
    raw_channel_id = ""

    while pos + 16 <= n_bytes:
        dg_size = struct.unpack_from("<i", data, pos)[0]
        if dg_size < 12 or pos + 8 + dg_size > n_bytes:
            break
        dg_type_raw, _filetime = struct.unpack_from("<4sq", data, pos + 4)
        dg_type = dg_type_raw.decode("ascii", errors="replace")
        payload_start = pos + 16
        payload_end = pos + 4 + dg_size

        if dg_type == "XML0":
            xml_txt = data[payload_start:payload_end].decode("utf-8", errors="replace").rstrip("\x00").strip()
            if xml_txt:
                try:
                    root = ET.fromstring(xml_txt)
                    if root.tag == "Configuration":
                        tr = root.find(".//Transducer")
                        if tr is not None:
                            cfg_attr.update(tr.attrib)
                    elif root.tag == "Environment":
                        env_attr.update(root.attrib)
                    elif root.tag == "Parameter":
                        ch = root.find("Channel")
                        if ch is not None:
                            param_attr.update(ch.attrib)
                except ET.ParseError:
                    pass

        elif dg_type == "FIL1" and payload_end - payload_start >= 136:
            stage, _spare = struct.unpack_from("<hh", data, payload_start)
            if stage not in seen_stages:
                n_coef, dec_fac = struct.unpack_from("<hh", data, payload_start + 132)
                need_bytes = 136 + int(n_coef) * 8
                if n_coef > 0 and dec_fac > 0 and payload_start + need_bytes <= payload_end:
                    coefs = np.frombuffer(data, dtype="<c8", count=n_coef, offset=payload_start + 136)
                    fil1_stages.append({
                        "stage": int(stage),
                        "decimation_factor": int(dec_fac),
                        "n_coef": int(n_coef),
                        "peak_abs": float(np.max(np.abs(coefs))),
                    })
                    seen_stages.add(int(stage))
                    total_decimation *= int(dec_fac)
                    if stage == 1:
                        # Store normalised peak bin fraction for stage-1 passband frequency estimation.
                        h_fft = np.abs(np.fft.fft(coefs, 4096))
                        f_norm = np.fft.fftfreq(4096, 1.0)
                        stage1_peak_hz = float(f_norm[int(np.argmax(h_fft))])

        elif dg_type == "RAW3" and payload_end - payload_start >= 140:
            ch_bytes = data[payload_start : payload_start + 128]
            raw_channel_id = ch_bytes.split(b"\x00", 1)[0].decode("ascii", errors="replace")
            dtype_code, _spare, _offset, count = struct.unpack_from("<hhii", data, payload_start + 128)
            sample_off = payload_start + 140
            avail = payload_end - sample_off

            if dtype_code & 0x08:
                n_sec = max(1, (dtype_code >> 8) & 0xFF)
                need = int(count) * n_sec * 8
                if count > 0 and avail >= need:
                    arr = np.frombuffer(data, dtype="<c8", count=int(count) * n_sec, offset=sample_off)
                    arr = np.ascontiguousarray(arr.reshape(int(count), n_sec).T, dtype=np.complex64)
                    pings.append(arr)
                    is_complex_out = True
                    n_sectors_out = n_sec
                    if len(pings) >= int(max_pings):
                        break
            elif dtype_code & 0x03:
                has_power = bool(dtype_code & 0x01)
                has_angle = bool(dtype_code & 0x02)
                step_bytes = (2 if has_power else 0) + (2 if has_angle else 0)
                if step_bytes > 0 and count > 0 and avail >= int(count) * step_bytes:
                    is_complex_out = False
                    n_sectors_out = 1
                    cur = sample_off
                    if has_power:
                        pwr_i16 = np.frombuffer(data, dtype="<i2", count=int(count), offset=cur).astype(np.float32)
                        pwr_db = pwr_i16 * (10.0 * np.log10(2.0) / 256.0)
                        pings.append(np.power(10.0, pwr_db / 10.0)[None, :].astype(np.float32))
                        cur += int(count) * 2
                    if has_angle:
                        ang_i8 = np.frombuffer(data, dtype="<i1", count=int(count) * 2, offset=cur).reshape(int(count), 2)
                        sens_al = float(cfg_attr.get("AngleSensitivityAlongship", 18.0))
                        sens_at = float(cfg_attr.get("AngleSensitivityAthwartship", 18.0))
                        # Simrad compressed electrical angle: 180 / 128 deg per step, divided by AngleSensitivity.
                        angles_along.append(ang_i8[:, 1].astype(np.float32) * (180.0 / 128.0) / max(sens_al, 1.0e-3))
                        angles_athwart.append(ang_i8[:, 0].astype(np.float32) * (180.0 / 128.0) / max(sens_at, 1.0e-3))
                    if len(pings) >= int(max_pings):
                        break

        pos += 8 + dg_size

    del data
    if not pings:
        raise ValueError(f"{path}: no valid RAW3 pings found")

    sample_interval = float(param_attr.get("SampleInterval", 8.0e-6))
    fs_hz = 1.0 / sample_interval
    nom_fc = float(cfg_attr.get("Frequency", 200000.0))
    f0 = float(param_attr.get("FrequencyStart", nom_fc))
    f1 = float(param_attr.get("FrequencyEnd", f0))
    fc_sweep = 0.5 * (f0 + f1)

    # Infer exact Nyquist-aliased baseband demodulation center when WBT FIL1 decimation is present.
    if stage1_peak_hz is not None and total_decimation > 1:
        fs_adc = fs_hz * float(total_decimation)
        f_pass_hz = stage1_peak_hz * fs_adc
        if f_pass_hz < 0.0:
            f_pass_hz += fs_adc
        # Closest multiple of fs_hz to the stage-1 passband center gives the aliased DC frequency.
        k_alias = int(round(f_pass_hz / fs_hz))
        demod_hz = float(k_alias * fs_hz)
    else:
        demod_hz = fc_sweep

    return Ek80ParsedData(
        pings=pings,
        is_complex=is_complex_out,
        n_sectors=n_sectors_out,
        sample_rate_hz=fs_hz,
        center_frequency_hz=fc_sweep,
        demod_frequency_hz=demod_hz,
        f_start_hz=f0,
        f_stop_hz=f1,
        pulse_duration_s=float(param_attr.get("PulseDuration", 0.001024)),
        sound_speed_m_s=float(env_attr.get("SoundSpeed", 1480.0)),
        environment_depth_m=float(env_attr.get("Depth", 0.0)),
        beamwidth_along_deg=float(cfg_attr.get("BeamWidthAlongship", 7.0)),
        beamwidth_athwart_deg=float(cfg_attr.get("BeamWidthAthwartship", 7.0)),
        angle_sensitivity_along=float(cfg_attr.get("AngleSensitivityAlongship", 26.0)),
        angle_sensitivity_athwart=float(cfg_attr.get("AngleSensitivityAthwartship", 26.0)),
        equivalent_beam_angle_db=float(cfg_attr.get("EquivalentBeamAngle", -21.0)),
        transmit_power_w=float(param_attr.get("TransmitPower", 75.0)),
        slope=float(param_attr.get("Slope", 0.01)),
        channel_id=param_attr.get("ChannelID", raw_channel_id),
        transducer_name=cfg_attr.get("TransducerName", "ES200-7CDK-Split"),
        beam_type=int(float(cfg_attr.get("BeamType", 17))),
        fil1_stages=fil1_stages,
        angles_along_deg=angles_along if angles_along else None,
        angles_athwart_deg=angles_athwart if angles_athwart else None,
    )


def ek80_split_beam_positions(n_sectors: int, *, radius_m: float = 0.018) -> np.ndarray:
    """Phase-center coordinates `(x, y, z)` in metres for 3- or 4-sector split-beam transducers."""
    angles = np.linspace(0.0, 2.0 * np.pi, int(n_sectors), endpoint=False)
    return np.column_stack([radius_m * np.cos(angles), radius_m * np.sin(angles), np.zeros(int(n_sectors))])


def ek80_pings_to_records(
    parsed: Ek80ParsedData,
    *,
    sonar_depth_m: float,
    water_depth_m: float,
    rx_radius_m: float = 0.018,
    array_id: str = "ek80_split_beam",
) -> list:
    """Convert parsed EK80 split-beam complex I/Q pings into validated `gpusonar` `PingRecord`s."""
    from gpusonar import _gpusonar as core

    if not parsed.is_complex:
        raise ValueError("ek80_pings_to_records requires complex I/Q RAW3 pings")
    pos = ek80_split_beam_positions(parsed.n_sectors, radius_m=rx_radius_m)
    is_fm = abs(parsed.f_stop_hz - parsed.f_start_hz) > 1.0
    wf_type = core.WaveformType.Lfm if is_fm else core.WaveformType.Cw

    # Use common sample count across pings so batch calibration stacks cleanly.
    n_min = min(p.shape[1] for p in parsed.pings)
    sl_db = 171.0 + 10.0 * np.log10(max(parsed.transmit_power_w, 1.0)) + 25.0
    df_shift = float(parsed.demod_frequency_hz) - float(parsed.center_frequency_hz)
    t_vec = np.arange(n_min, dtype=np.float64) / float(parsed.sample_rate_hz)
    shift_phasor = np.exp(1j * 2.0 * np.pi * df_shift * t_vec)[None, :] if abs(df_shift) > 1.0e-3 else None

    records = []
    for seq, arr in enumerate(parsed.pings):
        rec = core.PingRecord()
        s = rec.samples
        s.kind = core.SampleKind.ComplexBaseband
        bb = arr[:, :n_min].astype(np.complex64, copy=True)
        if shift_phasor is not None:
            bb = (bb * shift_phasor).astype(np.complex64)
        s.array = np.ascontiguousarray(bb, dtype=np.complex64)
        s.sample_rate = float(parsed.sample_rate_hz)
        s.center_frequency = float(parsed.center_frequency_hz)
        s.start_time = 0.0
        rec.samples = s

        w = rec.transmit.waveform
        w.type = wf_type
        w.f_start = float(parsed.f_start_hz)
        w.f_stop = float(parsed.f_stop_hz)
        w.duration = float(parsed.pulse_duration_s)
        w.window_alpha = float(np.clip(2.0 * parsed.slope, 0.02, 0.25))
        w.amplitude = 1.0
        w.source_level_db = float(sl_db)
        tx = rec.transmit
        tx.waveform = w
        tx.kind = core.TransmitKind.Point
        tx.time_ns = int(seq * 1_000_000_000)
        rec.transmit = tx

        geo = rec.geometry
        pose = core.Pose()
        pose.position = (0.0, 0.0, float(sonar_depth_m))
        pose.rpy = (0.0, 0.0, 0.0)
        geo.rx_pose = pose
        geo.tx_pose = pose
        elems = []
        for p_xyz in pos:
            e = core.Element()
            e.lever_arm = tuple(float(v) for v in p_xyz)
            e.boresight = (0.0, 0.0, 1.0)
            e.beamwidth_az = float("nan")
            e.beamwidth_el = float("nan")
            elems.append(e)
        geo.rx = elems
        txe = core.Element()
        txe.lever_arm = (0.0, 0.0, 0.0)
        txe.boresight = (0.0, 0.0, 1.0)
        txe.beamwidth_az = float("nan")
        txe.beamwidth_el = float("nan")
        geo.tx = txe
        rec.geometry = geo

        env = rec.environment
        env.sound_speed = float(parsed.sound_speed_m_s)
        env.water_depth = float(water_depth_m)
        rec.environment = env

        rec.set_default_channel_tables()
        meta = rec.metadata
        meta.array_id = array_id
        meta.mode = core.Mode.Flank
        meta.sequence = int(seq)
        meta.extra_json = json.dumps({
            "source": "simrad_ek80_raw",
            "transducer": parsed.transducer_name,
            "channel_id": parsed.channel_id,
            "demod_hz": parsed.demod_frequency_hz,
        })
        rec.metadata = meta
        records.append(rec)
    return records


# =================================================================================================
# UACR multi-channel ocean noise & Watermark/UACR helpers
# =================================================================================================

class UacrNoiseAdapter:
    """Generates real multi-channel ocean ambient noise from a UACR noise `.mat` (`beta` FIR matrix)."""

    def __init__(self, mat_path: str | Path, target_rms: float, sample_rate_hz: float):
        with h5py.File(str(mat_path), "r") as f:
            self.beta = np.asarray(f["beta"][()], dtype=np.float64)   # [K, M_tot, M_tot]
            self.fs_uacr = float(f["Fs"][()].ravel()[0])
            self.fc_uacr = float(f["fc"][()].ravel()[0])
            self.alpha = float(f["alpha"][()].ravel()[0])
        self.target_rms = float(target_rms)
        self.sample_rate_hz = float(sample_rate_hz)
        self.source_name = Path(mat_path).name

    def generate(self, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        k_len, m_tot, _ = self.beta.shape
        if abs(self.sample_rate_hz - self.fs_uacr) < 1.0e-3:
            n_uacr = int(n_samples)
            ratio = None
        else:
            ratio = Fraction(self.sample_rate_hz / self.fs_uacr).limit_denominator(512)
            n_uacr = int(np.ceil(float(n_samples) / float(ratio))) + 16

        eta = rng.standard_normal((m_tot, n_uacr + k_len - 1))
        y = np.zeros((m_tot, n_uacr), dtype=np.float64)
        for k in range(k_len):
            y += self.beta[k] @ eta[:, k : k + n_uacr]

        if ratio is not None:
            y = resample_poly(y, ratio.numerator, ratio.denominator, axis=1)[:, :n_samples]
        else:
            y = y[:, :n_samples]

        rms = float(np.sqrt(np.mean(y ** 2)))
        if rms > 0.0:
            y = y * (self.target_rms / rms)
        return y


def _uncalibrated_rms_db(cal) -> float:
    """Compute initial uncalibrated scenario RMS residual (up to single gain scalar in relative mode)."""
    ok = np.isfinite(cal.observed_db) & np.isfinite(cal.fitted_db)
    uncal_lin = np.zeros_like(cal.observed_db, dtype=np.float64)
    for idx, b in enumerate(cal.boundaries):
        p_db = cal.parts_db.get(f"boundary:{idx}")
        if p_db is not None and np.isfinite(b["offset_db"]):
            uncal_lin += np.power(10.0, (p_db - b["offset_db"]) / 10.0)
    if cal.noise_offset_db is not None and "noise" in cal.parts_db:
        uncal_lin += np.power(10.0, (cal.parts_db["noise"] - cal.noise_offset_db) / 10.0)
    uncal_db = 10.0 * np.log10(np.maximum(uncal_lin, 1.0e-300))
    if cal.levels == "relative":
        shift = float(np.median(cal.observed_db[ok] - uncal_db[ok]))
        uncal_db = uncal_db + shift
    return float(np.sqrt(np.mean((cal.observed_db[ok] - uncal_db[ok]) ** 2)))


def _slice_uacr_channel(path: Path, n_snapshots: int = 64, n_channels: int = 4):
    """Memory-safe HDF5 sliced read of `UACR purple_5.mat` (`338 MB`) keeping peak RSS tiny."""
    from gpusonar.sim import channel_replay as cr

    with h5py.File(str(path), "r") as f:
        raw_h = f["h_hat"][:n_snapshots, :n_channels, :]
        h_arr = raw_h["real"] + 1j * raw_h["imag"]
        fs_delay = float(f["params"]["fs_delay"][()].ravel()[0])
        fs_time = float(f["params"]["fs_time"][()].ravel()[0])
        fc = float(f["params"]["fc"][()].ravel()[0])
        el_spacing = float(f["meta"]["element_spacing"][()].ravel()[0])
        phase = None
        phase_kind = ""
        # Keep sliced channel baseband/phase compact.
        ch = cr.TimeVaryingChannel(
            h=np.ascontiguousarray(h_arr, dtype=np.complex128),
            fs_time=fs_time,
            fs_delay=fs_delay,
            fc=fc,
            phase=phase,
            phase_kind=phase_kind,
            meta={"element_spacing_m": el_spacing, "sliced_snapshots": n_snapshots, "sliced_channels": n_channels},
            name=f"{path.stem}_4ch_slice",
        )
    del raw_h, h_arr
    gc.collect()
    return ch, el_spacing


# =================================================================================================
# Main 3-part calibration pipeline
# =================================================================================================

def run_calibration(
    paths: dict[str, Path],
    *,
    max_ek80_pings: int = 18,
    out_json: Path = DEFAULT_JSON,
    out_yaml: Path = DEFAULT_YAML,
    out_plot: Path = DEFAULT_PLOT,
) -> dict:
    import gpusonar as gs
    from gpusonar import recon, simcal
    from gpusonar.config import load_scenario_config
    from gpusonar.sim import channel_replay as cr
    from tools.open_data_inspect import load_watermark_mat, synthesize_watermark_ping_records

    host = gs.core.Backend.Host

    # ---------------------------------------------------------------------------------------------
    # PART 1: True Short-Range Monostatic Active Split-Beam (Simrad EK80 .raw)
    # ---------------------------------------------------------------------------------------------
    print("[part 1] EK80 calibration target (short-range monostatic 3-sector split-beam)...")
    p_cal = parse_ek80_raw(paths["ek80_cal"], max_pings=max_ek80_pings)
    recs_cal = ek80_pings_to_records(p_cal, sonar_depth_m=6.5, water_depth_m=20.5, array_id="ek80_cal_target")
    pos_3 = ek80_split_beam_positions(p_cal.n_sectors, radius_m=0.018)

    scen_ek_cal = load_scenario_config(
        "popoto_trial_100m",
        {
            "fidelity": "free_field",
            "sonar_overrides": {
                "nominal_sound_speed": p_cal.sound_speed_m_s,
                "array": {
                    "layout_choice": "dense",
                    "layouts": {"dense": {"layout": "explicit", "positions": pos_3.tolist(), "origin": [0.0, 0.0, 0.0]}},
                },
                "transmit": {
                    "lever_arm": [0.0, 0.0, 0.0],
                    "boresight": [0.0, 0.0, 1.0],
                    "waveform": {
                        "type": "lfm",
                        "f_start": p_cal.f_start_hz,
                        "f_stop": p_cal.f_stop_hz,
                        "duration": p_cal.pulse_duration_s,
                        "window_alpha": 0.1,
                        "source_level_db_rms": 195.0,
                    },
                },
                "receive": {
                    "kind": "baseband",
                    "sample_rate": p_cal.sample_rate_hz,
                    "sensitivity_db": -180.0,
                    "gain_db": 0.0,
                    "window": {"range": [4.5, 19.0]},
                },
            },
            "environment": {
                "water_depth_m": 20.5,
                "sound_speed_m_s": p_cal.sound_speed_m_s,
                "overrides": {"sound_speed_m_s": "Simrad EK80 XML0"},
            },
            "platform": {"position": [0.0, 0.0, 6.5], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
            "pings": {"count": 4, "interval": 1.0},
            "scene": [],
            "reverberation": [{"mu_db": -27.0}],
            "receiver": {"adc": False, "ambient_noise": {"level_db": 45.0}},
            "seed": 42,
        },
    )
    scen_ek_cal.pop("propagation", None)
    cal_ek_target = simcal.calibrate_hydrophones(
        recs_cal, scen_ek_cal, levels="relative", anchor="noise", pings=4, bins=32, ranges=[4.5, 19.0], backend=host
    )
    uncal_ek_target = _uncalibrated_rms_db(cal_ek_target)

    # Measure calibration sphere echo SNR & coherent split-beam sector correlation directly.
    comp_cal = [r.copy() for r in recs_cal]
    recon.prepare(comp_cal, compress=True, backend=host)
    pwr_cal = np.median(np.abs(np.stack([np.asarray(r.samples.array) for r in comp_cal], axis=0)) ** 2, axis=(0, 1))
    r_cal_vec = 0.5 * p_cal.sound_speed_m_s * (
        comp_cal[0].samples.start_time + np.arange(len(pwr_cal), dtype=np.float64) / comp_cal[0].samples.sample_rate
    )
    sphere_mask = (r_cal_vec >= 6.0) & (r_cal_vec <= 11.5)
    idx_sph = int(np.flatnonzero(sphere_mask)[np.argmax(pwr_cal[sphere_mask])])
    sphere_range_m = float(r_cal_vec[idx_sph])
    bg_mask = (r_cal_vec >= 5.0) & (r_cal_vec <= 12.5) & (np.abs(r_cal_vec - sphere_range_m) > 0.6)
    sphere_snr_db = float(10.0 * np.log10(max(pwr_cal[idx_sph], 1e-300) / max(float(np.median(pwr_cal[bg_mask])), 1e-300)))
    win_sph = slice(max(0, idx_sph - 8), min(len(pwr_cal), idx_sph + 9))
    seg_sph = np.asarray(comp_cal[0].samples.array)[:, win_sph]
    corr_sph = np.abs(np.corrcoef(seg_sph))
    iu3 = np.triu_indices(p_cal.n_sectors, 1)
    sphere_sector_coh = [float(corr_sph[i, j]) for i, j in zip(*iu3)]

    ek_target_plot = {
        "ranges_m": cal_ek_target.ranges.tolist(),
        "observed_db": cal_ek_target.observed_db.tolist(),
        "fitted_db": cal_ek_target.fitted_db.tolist(),
        "boundary_db": cal_ek_target.parts_db["boundary:0"].tolist(),
        "noise_db": cal_ek_target.parts_db["noise"].tolist(),
    }
    del p_cal, recs_cal, comp_cal, pwr_cal
    gc.collect()

    print("[part 1] EK80 Polar Front (short-range monostatic 3-sector split-beam)...")
    p_pol = parse_ek80_raw(paths["ek80_polarfront"], max_pings=max_ek80_pings)
    recs_pol = ek80_pings_to_records(p_pol, sonar_depth_m=3.0, water_depth_m=160.0, array_id="ek80_polarfront")
    scen_ek_pol = load_scenario_config(
        "popoto_trial_100m",
        {
            "fidelity": "free_field",
            "sonar_overrides": {
                "nominal_sound_speed": p_pol.sound_speed_m_s,
                "array": {
                    "layout_choice": "dense",
                    "layouts": {"dense": {"layout": "explicit", "positions": pos_3.tolist(), "origin": [0.0, 0.0, 0.0]}},
                },
                "transmit": {
                    "lever_arm": [0.0, 0.0, 0.0],
                    "boresight": [0.0, 0.0, 1.0],
                    "waveform": {
                        "type": "lfm",
                        "f_start": p_pol.f_start_hz,
                        "f_stop": p_pol.f_stop_hz,
                        "duration": p_pol.pulse_duration_s,
                        "window_alpha": 0.1,
                        "source_level_db_rms": 195.0,
                    },
                },
                "receive": {
                    "kind": "baseband",
                    "sample_rate": p_pol.sample_rate_hz,
                    "sensitivity_db": -180.0,
                    "gain_db": 0.0,
                    "window": {"range": [3.0, 55.0]},
                },
            },
            "environment": {
                "water_depth_m": 160.0,
                "sound_speed_m_s": p_pol.sound_speed_m_s,
                "overrides": {"sound_speed_m_s": "Simrad EK80 XML0"},
            },
            "platform": {"position": [0.0, 0.0, 3.0], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
            "pings": {"count": 4, "interval": 1.0},
            "scene": [],
            "reverberation": [{"boundary_z": 0.0, "model": "lambert", "mu_db": -30.0}],
            "receiver": {"adc": False, "ambient_noise": {"level_db": 45.0}},
            "seed": 43,
        },
    )
    scen_ek_pol.pop("propagation", None)
    cal_ek_pol = simcal.calibrate_hydrophones(
        recs_pol, scen_ek_pol, levels="relative", anchor="noise", pings=4, bins=36, ranges=[3.0, 55.0], backend=host
    )
    uncal_ek_pol = _uncalibrated_rms_db(cal_ek_pol)
    del p_pol, recs_pol
    gc.collect()

    # ---------------------------------------------------------------------------------------------
    # PART 2: Real 4-Hydrophone (Watermark BCH1 & UACR SPACE'08) & 4/16-Hydrophone (Watermark KAU1)
    # ---------------------------------------------------------------------------------------------
    print("[part 2A] Watermark BCH1 (4 hydrophones, 32.5-37.5 kHz, 20 m Brest harbour)...")
    ch_bch = load_watermark_mat(paths["bch1"])
    dp_bch = cr.delay_profile(ch_bch)
    bch_arrivals_ms = [
        [round(float(k / ch_bch.fs_delay * 1.0e3), 3) for k in cr.find_arrivals(dp_bch["total"][m], n=3, min_separation=4, threshold_db=-18.0)]
        for m in range(ch_bch.n_receivers)
    ]
    noise_bch = UacrNoiseAdapter(paths["purple_noise_1"], target_rms=0.015, sample_rate_hz=100000.0)
    rx_pos_bch = np.array([[0.0, 0.0, 3.0], [0.0, 0.0, 4.0], [0.0, 0.0, 5.0], [0.0, 0.0, 6.0]], dtype=np.float64)
    recs_bch = synthesize_watermark_ping_records(
        ch_bch,
        n_channels=4,
        waveform_type="lfm",
        f_start_hz=33000.0,
        f_stop_hz=37000.0,
        pulse_duration_s=0.015,
        sample_rate_hz=100000.0,
        ping_times_s=[0.5, 5.0, 10.0, 15.0, 20.0],
        noise_model=noise_bch,
        water_depth_m=20.0,
        rx_positions_m=rx_pos_bch,
        tx_lever_arm_m=(0.0, 0.0, 2.0),
        array_id="watermark_bch1_4ch",
        seed=11,
    )
    scen_bch = load_scenario_config(
        "popoto_trial_100m",
        {
            "fidelity": "free_field",
            "sonar_overrides": {
                "array": {
                    "layout_choice": "dense",
                    "layouts": {"dense": {"layout": "explicit", "positions": rx_pos_bch.tolist(), "origin": [0.0, 0.0, 0.0]}},
                },
                "transmit": {
                    "lever_arm": [0.0, 0.0, 2.0],
                    "waveform": {
                        "type": "lfm",
                        "f_start": 33.0e+3,
                        "f_stop": 37.0e+3,
                        "duration": 0.015,
                        "window_alpha": 0.1,
                        "source_level_db_rms": 180.0,
                    },
                },
                "receive": {
                    "kind": "real",
                    "sample_rate": 100.0e+3,
                    "sensitivity_db": -208.0,
                    "gain_db": 43.0,
                    "window": {"range": [12.5, 72.0]},
                },
            },
            "environment": {"water_depth_m": 20.0, "water_depth_known": True},
            "platform": {"position": [0.0, 0.0, 4.5], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
            "pings": {"count": 4, "interval": 1.0},
            "scene": [],
            "reverberation": [{"boundary_z": 20.0, "model": "lambert", "mu_db": -27.0}],
            "receiver": {"adc": False, "ambient_noise": {"level_db": 45.0}},
            "seed": 17,
        },
    )
    scen_bch.pop("propagation", None)
    cal_bch = simcal.calibrate_hydrophones(
        recs_bch, scen_bch, levels="relative", anchor="noise", pings=4, bins=40, ranges=[12.5, 72.0], backend=host
    )
    uncal_bch = _uncalibrated_rms_db(cal_bch)
    bch_plot = {
        "ranges_m": cal_bch.ranges.tolist(),
        "observed_db": cal_bch.observed_db.tolist(),
        "fitted_db": cal_bch.fitted_db.tolist(),
        "boundary_db": cal_bch.parts_db["boundary:0"].tolist(),
        "noise_db": cal_bch.parts_db["noise"].tolist(),
    }
    del ch_bch, dp_bch, recs_bch, noise_bch
    gc.collect()

    print("[part 2B] Watermark KAU1 (4-ch vs 16-ch, Popoto 4.2-6.0 kHz HFM, 100 m Kauai)...")
    ch_kau_raw = load_watermark_mat(paths["kau1"])
    kau_rms = float(np.sqrt(np.mean(np.abs(ch_kau_raw.h) ** 2)))
    ch_kau = cr.TimeVaryingChannel(
        h=ch_kau_raw.h / max(kau_rms, 1.0e-12),
        fs_time=ch_kau_raw.fs_time,
        fs_delay=ch_kau_raw.fs_delay,
        fc=ch_kau_raw.fc,
        meta=ch_kau_raw.meta,
        name=ch_kau_raw.name,
    )
    del ch_kau_raw
    dp_kau = cr.delay_profile(ch_kau)
    kau_arrivals_ms_4 = [
        [round(float(k / ch_kau.fs_delay * 1.0e3), 3) for k in cr.find_arrivals(dp_kau["total"][m], n=3, min_separation=4, threshold_db=-18.0)]
        for m in range(4)
    ]

    # Sample rate 48 kHz = 6 * fs_tau (exact rational replay) and 1:1 with UACR noise Fs = 48 kHz!
    # Use 32-channel purple_noise_1.mat so both 4-ch and 16-ch KAU1 use native UACR channels.
    noise_kau = UacrNoiseAdapter(paths["purple_noise_1"], target_rms=0.02, sample_rate_hz=48000.0)
    rx_pos_kau4 = np.column_stack([np.zeros(4), np.zeros(4), np.linspace(30.0, 41.25, 4)])
    rx_pos_kau16 = np.column_stack([np.zeros(16), np.zeros(16), np.linspace(30.0, 86.25, 16)])

    recs_kau4 = synthesize_watermark_ping_records(
        ch_kau,
        n_channels=4,
        waveform_type="hfm",
        f_start_hz=4200.0,
        f_stop_hz=6000.0,
        pulse_duration_s=0.04,
        sample_rate_hz=48000.0,
        ping_times_s=[0.5, 5.0, 10.0, 15.0],
        noise_model=noise_kau,
        water_depth_m=100.0,
        rx_positions_m=rx_pos_kau4,
        array_id="watermark_kau1_4ch",
        seed=21,
    )
    scen_kau4 = load_scenario_config(
        "popoto_trial_100m",
        {
            "fidelity": "free_field",
            "sonar_overrides": {
                "array": {
                    "layout_choice": "dense",
                    "layouts": {"dense": {"layout": "explicit", "positions": rx_pos_kau4.tolist(), "origin": [0.0, 0.0, 0.0]}},
                },
                "transmit": {
                    "lever_arm": [0.0, 0.0, 0.0],
                    "waveform": {
                        "type": "hfm",
                        "f_start": 4.2e+3,
                        "f_stop": 6.0e+3,
                        "duration": 0.04,
                        "window_alpha": 0.1,
                        "source_level_db_rms": 197.0,
                    },
                },
                "receive": {
                    "kind": "real",
                    "sample_rate": 48.0e+3,
                    "sensitivity_db": -208.0,
                    "gain_db": 43.0,
                    "window": {"range": [32.0, 95.0]},
                },
            },
            "environment": {"water_depth_m": 100.0, "water_depth_known": True},
            "platform": {"position": [0.0, 0.0, 35.0], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
            "pings": {"count": 4, "interval": 1.0},
            "scene": [],
            "reverberation": [{"mu_db": -27.0}],
            "receiver": {"adc": False, "ambient_noise": {"level_db": 55.0}},
            "seed": 22,
        },
    )
    scen_kau4.pop("propagation", None)
    cal_kau4 = simcal.calibrate_hydrophones(
        recs_kau4, scen_kau4, levels="relative", anchor="noise", pings=4, bins=40, ranges=[32.0, 95.0], backend=host
    )
    uncal_kau4 = _uncalibrated_rms_db(cal_kau4)
    kau4_plot = {
        "ranges_m": cal_kau4.ranges.tolist(),
        "observed_db": cal_kau4.observed_db.tolist(),
        "fitted_db": cal_kau4.fitted_db.tolist(),
    }
    del recs_kau4
    gc.collect()

    recs_kau16 = synthesize_watermark_ping_records(
        ch_kau,
        n_channels=16,
        waveform_type="hfm",
        f_start_hz=4200.0,
        f_stop_hz=6000.0,
        pulse_duration_s=0.04,
        sample_rate_hz=48000.0,
        ping_times_s=[0.5, 5.0, 10.0, 15.0],
        noise_model=noise_kau,
        water_depth_m=100.0,
        rx_positions_m=rx_pos_kau16,
        array_id="watermark_kau1_16ch",
        seed=23,
    )
    scen_kau16 = load_scenario_config(
        "popoto_trial_100m",
        {
            "fidelity": "free_field",
            "sonar_overrides": {
                "array": {
                    "layout_choice": "dense",
                    "layouts": {"dense": {"layout": "explicit", "positions": rx_pos_kau16.tolist(), "origin": [0.0, 0.0, 0.0]}},
                },
                "transmit": {
                    "lever_arm": [0.0, 0.0, 0.0],
                    "waveform": {
                        "type": "hfm",
                        "f_start": 4.2e+3,
                        "f_stop": 6.0e+3,
                        "duration": 0.04,
                        "window_alpha": 0.1,
                        "source_level_db_rms": 197.0,
                    },
                },
                "receive": {
                    "kind": "real",
                    "sample_rate": 48.0e+3,
                    "sensitivity_db": -208.0,
                    "gain_db": 43.0,
                    "window": {"range": [32.0, 95.0]},
                },
            },
            "environment": {"water_depth_m": 100.0, "water_depth_known": True},
            "platform": {"position": [0.0, 0.0, 58.0], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
            "pings": {"count": 4, "interval": 1.0},
            "scene": [],
            "reverberation": [{"mu_db": -27.0}],
            "receiver": {"adc": False, "ambient_noise": {"level_db": 55.0}},
            "seed": 24,
        },
    )
    scen_kau16.pop("propagation", None)
    cal_kau16 = simcal.calibrate_hydrophones(
        recs_kau16, scen_kau16, levels="relative", anchor="noise", pings=4, bins=40, ranges=[32.0, 95.0], backend=host
    )
    uncal_kau16 = _uncalibrated_rms_db(cal_kau16)
    kau16_plot = {
        "ranges_m": cal_kau16.ranges.tolist(),
        "observed_db": cal_kau16.observed_db.tolist(),
        "fitted_db": cal_kau16.fitted_db.tolist(),
    }
    del ch_kau, dp_kau, recs_kau16, noise_kau
    gc.collect()

    print("[part 2C] UACR SPACE'08 purple_5.mat (4-ch slice, 15 m water, 12.5 kHz)...")
    ch_p5, el_sp_p5 = _slice_uacr_channel(paths["purple_5"], n_snapshots=64, n_channels=4)
    rx_pos_p5 = np.column_stack([np.zeros(4), np.zeros(4), 3.0 + np.arange(4) * el_sp_p5])
    fs_p5 = 8.0 * ch_p5.fs_delay
    noise_p5 = UacrNoiseAdapter(paths["purple_noise_1"], target_rms=0.003, sample_rate_hz=fs_p5)
    recs_p5 = synthesize_watermark_ping_records(
        ch_p5,
        n_channels=4,
        waveform_type="lfm",
        f_start_hz=10000.0,
        f_stop_hz=15000.0,
        pulse_duration_s=0.015,
        sample_rate_hz=fs_p5,
        ping_times_s=[0.05, 0.25, 0.45, 0.65],
        noise_model=noise_p5,
        water_depth_m=15.0,
        rx_positions_m=rx_pos_p5,
        array_id="uacr_space08_purple5_4ch",
        seed=33,
    )
    scen_p5 = load_scenario_config(
        "popoto_trial_100m",
        {
            "fidelity": "free_field",
            "sonar_overrides": {
                "array": {
                    "layout_choice": "dense",
                    "layouts": {"dense": {"layout": "explicit", "positions": rx_pos_p5.tolist(), "origin": [0.0, 0.0, 0.0]}},
                },
                "transmit": {
                    "lever_arm": [0.0, 0.0, 0.0],
                    "waveform": {
                        "type": "lfm",
                        "f_start": 10.0e+3,
                        "f_stop": 15.0e+3,
                        "duration": 0.015,
                        "window_alpha": 0.1,
                        "source_level_db_rms": 180.0,
                    },
                },
                "receive": {
                    "kind": "real",
                    "sample_rate": float(fs_p5),
                    "sensitivity_db": -208.0,
                    "gain_db": 43.0,
                    "window": {"range": [12.5, 24.5]},
                },
            },
            "environment": {"water_depth_m": 15.0, "water_depth_known": True},
            "platform": {"position": [0.0, 0.0, 3.2], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
            "pings": {"count": 4, "interval": 1.0},
            "scene": [],
            "reverberation": [{"boundary_z": 15.0, "model": "lambert", "mu_db": -27.0}],
            "receiver": {"adc": False, "ambient_noise": {"level_db": 45.0}},
            "seed": 34,
        },
    )
    scen_p5.pop("propagation", None)
    cal_p5 = simcal.calibrate_hydrophones(
        recs_p5, scen_p5, levels="relative", anchor="noise", pings=4, bins=32, ranges=[12.5, 24.5], backend=host
    )
    uncal_p5 = _uncalibrated_rms_db(cal_p5)
    del ch_p5, recs_p5, noise_p5
    gc.collect()

    # ---------------------------------------------------------------------------------------------
    # PART 3: Real 4-Hydrophone Passive Ocean Noise (UACR purple_noise_1.mat & blue_noise.mat)
    # ---------------------------------------------------------------------------------------------
    print("[part 3] Real 4-hydrophone passive ocean noise (UACR purple_noise_1 & blue_noise)...")
    passive_results: dict[str, dict] = {}
    passive_plot: dict[str, dict] = {}
    rx_pos_uacr4 = np.column_stack([np.zeros(4), np.zeros(4), np.arange(4, dtype=np.float64) * 0.12])

    for key, mat_path, f_band in (
        ("purple_noise_1", paths["purple_noise_1"], (9500.0, 15500.0)),
        ("blue_noise", paths["blue_noise"], (10500.0, 15500.0)),
    ):
        adapter = UacrNoiseAdapter(mat_path, target_rms=1.0, sample_rate_hz=48000.0)
        rng_n = np.random.default_rng(77)
        y4 = adapter.generate(int(adapter.fs_uacr * 2.5), rng_n)[:4]
        res_band = simcal.calibrate_passive_hydrophones(
            y4,
            sample_rate=adapter.fs_uacr,
            rx_positions=rx_pos_uacr4,
            sound_speed=1500.0,
            f_band=f_band,
            nfft=1024,
            levels="relative",
        )
        coh_diag = simcal.compute_pairwise_coherence(
            y4,
            sample_rate=adapter.fs_uacr,
            rx_positions=rx_pos_uacr4,
            sound_speed=1500.0,
            f_band=f_band,
            nfft=512,
        )
        pairs_summary = [
            {
                "pair": pr["pair"],
                "spacing_m": float(pr["spacing_m"]),
                "mean_coherence_real": float(pr["mean_coherence_real"]),
                "mean_isotropic_expected": float(pr["mean_isotropic_expected"]),
                "isotropic_rms_residual": float(pr["isotropic_rms_residual"]),
            }
            for pr in coh_diag["pairs"]
        ]
        passive_results[key] = {
            "file": mat_path.name,
            "n_channels": int(res_band.n_channels),
            "n_pairs": len(pairs_summary),
            "sample_rate_hz": float(adapter.fs_uacr),
            "center_frequency_hz": float(adapter.fc_uacr),
            "alpha_stable": float(adapter.alpha),
            "f_band_hz": [float(f_band[0]), float(f_band[1])],
            "rms_residual_db": float(res_band.rms_residual_db),
            "spectral_level_db_1khz": float(res_band.spectral_level_db_1khz),
            "spectral_slope_db_per_decade": float(res_band.spectral_slope_db_per_decade),
            "coherence_model": str(res_band.coherence),
            "pairwise_coherence_rms": float(res_band.pairwise_coherence_rms),
            "spatial_scale_m": float(res_band.spatial_scale_m) if res_band.spatial_scale_m is not None else None,
            "isotropic_sinc_rms": float(coh_diag["isotropic_rms_residual"]),
            "pairs": pairs_summary,
        }
        passive_plot[key] = {
            "frequencies_hz": res_band.frequencies_hz.tolist(),
            "observed_psd_db": res_band.observed_psd_db.tolist(),
            "ambient_psd_db": res_band.ambient_psd_db.tolist(),
            "fitted_psd_db": res_band.fitted_psd_db.tolist(),
            "coh_freqs_hz": coh_diag["frequencies_hz"].tolist(),
            "coh_pair01_real": np.real(coh_diag["pairs"][0]["coherence"]).tolist(),
            "coh_pair01_iso": np.real(coh_diag["pairs"][0]["isotropic_expected"]).tolist(),
        }
        del adapter, y4
        gc.collect()

    # ---------------------------------------------------------------------------------------------
    # Assemble JSON & YAML summaries + 4-panel figure
    # ---------------------------------------------------------------------------------------------
    def _cal_summary(name: str, cal, uncal_rms: float, extra: dict | None = None) -> dict:
        out = {
            "name": name,
            "n_channels": int(cal.n_channels),
            "levels": str(cal.levels),
            "anchor": cal.anchor,
            "range_span_m": [float(cal.ranges[0]), float(cal.ranges[-1])],
            "n_bins": int(len(cal.ranges)),
            "uncalibrated_rms_db": float(uncal_rms),
            "calibrated_rms_db": float(cal.rms_residual_db),
            "rms_improvement_db": float(uncal_rms - cal.rms_residual_db),
            "boundaries": [
                {
                    "boundary_z_m": float(b["boundary_z"]),
                    "model": str(b["model"]),
                    "offset_db": float(b["offset_db"]) if np.isfinite(b["offset_db"]) else None,
                    "share": float(b["share"]),
                    "constrained": bool(b["constrained"]),
                }
                for b in cal.boundaries
            ],
            "noise_constrained": bool(cal.noise_constrained),
            "fitted_noise_level_db": float(cal.fitted_noise_level_db) if cal.fitted_noise_level_db is not None else None,
            "geometry_warning": cal.geometry_warning,
            "pairwise_coherence": cal.diagnostics.get("pairwise_coherence"),
            "multipath_geometry": cal.diagnostics.get("multipath_geometry"),
        }
        if extra:
            out.update(extra)
        return out

    summary = {
        "schema_version": "1.0",
        "package": "W5-2 (sonar-t6rm)",
        "part1_ek80_monostatic_split_beam": {
            "ek80_cal_target": _cal_summary(
                "Simrad EK80 ES200-7CDK-Split calibration target (Zenodo 14617117, CC0)",
                cal_ek_target,
                uncal_ek_target,
                {
                    "n_pings": int(max_ek80_pings),
                    "band_hz": [185000.0, 255000.0],
                    "sphere_range_m": sphere_range_m,
                    "sphere_snr_db": sphere_snr_db,
                    "sphere_sector_coherence": sphere_sector_coh,
                },
            ),
            "ek80_polarfront": _cal_summary(
                "Simrad EK80 ES200-7CDK-Split Polar Front (Zenodo 7463348, CC0)",
                cal_ek_pol,
                uncal_ek_pol,
                {"n_pings": int(max_ek80_pings), "band_hz": [185000.0, 255000.0]},
            ),
        },
        "part2_active_hydrophone_soundings": {
            "watermark_bch1_4ch": _cal_summary(
                "FFI Watermark BCH1 (4 hydrophones, 33-37 kHz LFM, 20 m Brest harbour + UACR noise)",
                cal_bch,
                uncal_bch,
                {"arrival_delays_ms_per_ch": bch_arrivals_ms},
            ),
            "watermark_kau1_4ch": _cal_summary(
                "FFI Watermark KAU1 (4-ch subset, Popoto 4.2-6.0 kHz HFM, 100 m Kauai + UACR noise)",
                cal_kau4,
                uncal_kau4,
                {"arrival_delays_ms_per_ch": kau_arrivals_ms_4},
            ),
            "watermark_kau1_16ch": _cal_summary(
                "FFI Watermark KAU1 (full 16-ch, Popoto 4.2-6.0 kHz HFM, 100 m Kauai + UACR noise)",
                cal_kau16,
                uncal_kau16,
            ),
            "uacr_space08_purple5_4ch": _cal_summary(
                "UACR SPACE'08 purple_5.mat (4-ch slice, 10-15 kHz LFM, 15 m water + UACR noise)",
                cal_p5,
                uncal_p5,
            ),
        },
        "part3_passive_ocean_noise_4ch": passive_results,
        "peak_rss_mb": round(_peak_rss_mb(), 2),
        "plot_curves": {
            "ek80_cal_target": ek_target_plot,
            "watermark_bch1_4ch": bch_plot,
            "watermark_kau1_4ch": kau4_plot,
            "watermark_kau1_16ch": kau16_plot,
            "passive_uacr": passive_plot,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[write] JSON -> {out_json}")

    # Write strict YAML-1.1 scenario overrides + metrics summary.
    yaml_doc = {
        "metadata": {
            "package": "W5-2 (sonar-t6rm)",
            "peak_rss_mb": round(_peak_rss_mb(), 2),
        },
        "ek80_cal_target_overrides": cal_ek_target.overrides(),
        "watermark_bch1_4ch_overrides": cal_bch.overrides(),
        "watermark_kau1_4ch_overrides": cal_kau4.overrides(),
        "watermark_kau1_16ch_overrides": cal_kau16.overrides(),
        "uacr_space08_purple5_4ch_overrides": cal_p5.overrides(),
        "passive_noise_4ch_summary": {
            k: {
                "spectral_level_db_1khz": v["spectral_level_db_1khz"],
                "spectral_slope_db_per_decade": v["spectral_slope_db_per_decade"],
                "rms_residual_db": v["rms_residual_db"],
                "coherence_model": v["coherence_model"],
                "pairwise_coherence_rms": v["pairwise_coherence_rms"],
            }
            for k, v in passive_results.items()
        },
    }
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(simcal.format_overrides_yaml(yaml_doc), encoding="utf-8")
    print(f"[write] YAML -> {out_yaml}")

    _render_4panel_figure(summary, out_plot)
    print(f"[write] PNG  -> {out_plot}")
    return summary


def _render_4panel_figure(summary: dict, out_plot: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = summary["plot_curves"]
    p1 = summary["part1_ek80_monostatic_split_beam"]["ek80_cal_target"]
    p2_bch = summary["part2_active_hydrophone_soundings"]["watermark_bch1_4ch"]
    p2_k4 = summary["part2_active_hydrophone_soundings"]["watermark_kau1_4ch"]
    p2_k16 = summary["part2_active_hydrophone_soundings"]["watermark_kau1_16ch"]
    p2_uacr = summary["part2_active_hydrophone_soundings"]["uacr_space08_purple5_4ch"]
    p3_purp = summary["part3_passive_ocean_noise_4ch"]["purple_noise_1"]
    p3_blue = summary["part3_passive_ocean_noise_4ch"]["blue_noise"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), constrained_layout=True)

    # Panel 1: Monostatic EK80 split-beam calibration target
    ax = axes[0, 0]
    c_ek = curves["ek80_cal_target"]
    ax.plot(c_ek["ranges_m"], c_ek["observed_db"], color="#0b0b0b", lw=2.0, label="EK80 observed (3-sector median)")
    ax.plot(c_ek["ranges_m"], c_ek["fitted_db"], color="#e85d2a", lw=1.8, ls="--",
            label=f"Calibrated fit ({p1['calibrated_rms_db']:.2f} vs {p1['uncalibrated_rms_db']:.2f} dB uncal)")
    ax.plot(c_ek["ranges_m"], c_ek["boundary_db"], color="#2a78d6", lw=1.2, alpha=0.85, label="Bottom boundary")
    ax.plot(c_ek["ranges_m"], c_ek["noise_db"], color="#1baf7a", lw=1.2, alpha=0.85, label="Noise anchor")
    ax.axvline(p1["sphere_range_m"], color="#8b5fd6", ls=":", lw=1.3,
               label=f"Cal sphere ({p1['sphere_range_m']:.2f} m, {p1['sphere_snr_db']:.1f} dB SNR)")
    ax.set_title("1. Real Simrad EK80 Split-Beam (185-255 kHz, 3 Sectors)", loc="left", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Range (m)")
    ax.set_ylabel("Relative Power (dB)")
    ax.set_ylim(min(c_ek["observed_db"]) - 8, max(c_ek["observed_db"]) + 8)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    # Panel 2: Watermark BCH1 4-hydrophone 35 kHz Brest harbour
    ax = axes[0, 1]
    c_bch = curves["watermark_bch1_4ch"]
    ax.plot(c_bch["ranges_m"], c_bch["observed_db"], color="#0b0b0b", lw=2.0, label="Watermark BCH1 (4 ch + UACR noise)")
    ax.plot(c_bch["ranges_m"], c_bch["fitted_db"], color="#e85d2a", lw=1.8, ls="--",
            label=f"Calibrated fit ({p2_bch['calibrated_rms_db']:.2f} vs {p2_bch['uncalibrated_rms_db']:.2f} dB uncal)")
    ax.plot(c_bch["ranges_m"], c_bch["boundary_db"], color="#2a78d6", lw=1.2, alpha=0.85, label="Fitted boundary term (Lambert, z = 20 m)")
    ax.plot(c_bch["ranges_m"], c_bch["noise_db"], color="#1baf7a", lw=1.2, alpha=0.85, label="UACR noise floor")
    ax.set_title("2. Watermark BCH1 4-Hydrophone (33-37 kHz LFM, 20 m Harbour)", loc="left", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("c t / 2 of the replayed one-way channel (m; delay axis, not target range)")
    ax.set_ylabel("Relative Power (dB)")
    ax.set_ylim(min(c_bch["observed_db"]) - 8, max(c_bch["observed_db"]) + 8)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    # Panel 3: Watermark KAU1 Popoto 4-6 kHz HFM 4-ch vs 16-ch
    ax = axes[1, 0]
    c_k4 = curves["watermark_kau1_4ch"]
    c_k16 = curves["watermark_kau1_16ch"]
    ax.plot(c_k4["ranges_m"], c_k4["observed_db"], color="#1f4e79", lw=1.9, label="KAU1 4-ch obs (4.2-6.0 kHz HFM)")
    ax.plot(c_k4["ranges_m"], c_k4["fitted_db"], color="#5b9bd5", lw=1.5, ls="--",
            label=f"KAU1 4-ch fit ({p2_k4['calibrated_rms_db']:.2f} vs {p2_k4['uncalibrated_rms_db']:.2f} dB)")
    ax.plot(c_k16["ranges_m"], c_k16["observed_db"], color="#7f3b08", lw=1.9, alpha=0.9, label="KAU1 16-ch obs")
    ax.plot(c_k16["ranges_m"], c_k16["fitted_db"], color="#e85d2a", lw=1.5, ls=":",
            label=f"KAU1 16-ch fit ({p2_k16['calibrated_rms_db']:.2f} vs {p2_k16['uncalibrated_rms_db']:.2f} dB)")
    ax.text(
        0.02, 0.05,
        f"SPACE'08 purple_5 (4-ch): {p2_uacr['calibrated_rms_db']:.2f} dB (uncal {p2_uacr['uncalibrated_rms_db']:.2f} dB)",
        transform=ax.transAxes, fontsize=8, bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.85, ec="#cccccc"),
    )
    ax.set_title("3. Watermark KAU1 Popoto HFM (4-ch vs 16-ch, 100 m Kauai)", loc="left", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("c t / 2 of the replayed one-way channel (m; delay axis, not target range)")
    ax.set_ylabel("Relative Power (dB)")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    # Panel 4: Real UACR 4-hydrophone passive ocean noise PSD & coherence fit
    ax = axes[1, 1]
    cp = curves["passive_uacr"]["purple_noise_1"]
    cb = curves["passive_uacr"]["blue_noise"]
    ax.plot(np.array(cp["frequencies_hz"]) * 1e-3, cp.get("ambient_psd_db", cp["observed_psd_db"]), color="#6a3d9a", lw=1.8,
            label=f"purple_noise_1 ambient (slope {p3_purp['spectral_slope_db_per_decade']:+.1f} dB/dec)")
    ax.plot(np.array(cp["frequencies_hz"]) * 1e-3, cp["fitted_psd_db"], color="#6a3d9a", lw=1.4, ls="--",
            label=f"purple fit ({p3_purp['rms_residual_db']:.2f} dB RMS)")
    ax.plot(np.array(cb["frequencies_hz"]) * 1e-3, cb.get("ambient_psd_db", cb["observed_psd_db"]), color="#0072b2", lw=1.8,
            label=f"blue_noise ambient (slope {p3_blue['spectral_slope_db_per_decade']:+.1f} dB/dec)")
    ax.plot(np.array(cb["frequencies_hz"]) * 1e-3, cb["fitted_psd_db"], color="#0072b2", lw=1.4, ls="--",
            label=f"blue fit ({p3_blue['rms_residual_db']:.2f} dB RMS, {p3_blue['coherence_model']})")
    ax.text(
        0.02, 0.05,
        f"6-pair coh RMS: blue={p3_blue['isotropic_sinc_rms']:.3f} (sinc), purple={p3_purp['pairwise_coherence_rms']:.3f}",
        transform=ax.transAxes, fontsize=8, bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.85, ec="#cccccc"),
    )
    ax.set_title("4. UACR Real 4-Hydrophone Passive Ocean Noise (PSD & Coherence)", loc="left", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("Relative PSD (dB)")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=7.8, loc="lower left", bbox_to_anchor=(0.0, 0.13))

    fig.suptitle("Open-Data 3/4/16-Hydrophone Active & Passive Calibration (Simrad EK80, Watermark, UACR)", fontsize=12, fontweight="bold")
    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_plot, dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch-and-run", action="store_true", help="fetch missing open datasets into --work-dir and run all 3 parts")
    ap.add_argument("--no-fetch", action="store_true", help="run using already-cached files in --work-dir without network access")
    ap.add_argument("--work-dir", default="/tmp/open_data_cal/w5_h4", help="cache directory for downloaded archives")
    ap.add_argument("--cleanup", action="store_true", help="remove --work-dir after writing calibration outputs")
    ap.add_argument("--max-ek80-pings", type=int, default=18, help="number of EK80 pings to process per file")
    ap.add_argument("--out-json", default=str(DEFAULT_JSON), help="output JSON path")
    ap.add_argument("--out-yaml", default=str(DEFAULT_YAML), help="output YAML overrides path")
    ap.add_argument("--out-plot", default=str(DEFAULT_PLOT), help="output 4-panel figure PNG path")
    ap.add_argument("--plot-from-json", action="store_true",
                    help="re-draw --out-plot from the committed --out-json alone (no data sets, no network)")
    args = ap.parse_args(argv)

    if args.plot_from_json:
        _render_4panel_figure(json.loads(Path(args.out_json).read_text(encoding="utf-8")), Path(args.out_plot))
        print(f"[write] PNG  -> {args.out_plot} (from {args.out_json})")
        return 0

    if not args.fetch_and_run and not args.no_fetch:
        ap.print_help()
        return 0

    work_dir = Path(args.work_dir)
    paths = ensure_datasets(work_dir, fetch=bool(args.fetch_and_run and not args.no_fetch))
    summary = run_calibration(
        paths,
        max_ek80_pings=int(args.max_ek80_pings),
        out_json=Path(args.out_json),
        out_yaml=Path(args.out_yaml),
        out_plot=Path(args.out_plot),
    )

    if args.cleanup:
        shutil.rmtree(work_dir, ignore_errors=True)
        print(f"[cleanup] removed {work_dir}")

    print(f"[done] peak RSS = {summary['peak_rss_mb']:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
