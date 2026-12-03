#!/usr/bin/env python3
"""Offline format inspector, sidecar generator, and Watermark ping synthesizer for open sonar data.

    PYTHONPATH=python python3 tools/open_data_inspect.py PATH [--format json|yaml]
        [--sidecar-out FILE.yaml] [--pitch-m 0.027] [--popoto-center-hz 23000]

Zero network access: inspects a local file or directory and prints a structured JSON or YAML
summary together with a ready-to-edit `gpusonar` configuration / sidecar stub:

1. Multi-channel `.wav` (`ShipsEar`, `MBARI MARS`, `SanctSound`, `DCLDE`, `ONC`, `Popoto` bench):
   sample rate, channel count, duration, Nyquist check against Popoto's `23 kHz` centre and
   `18–38 kHz` band, and a YAML sidecar stub valid for `gpusonar.sources.WavSource` and
   `tools/fit_noise.py` (with explicit YAML-1.1 floats, never malformed `e3` strings).
2. FFI `Watermark` / `UACR` `.mat` (`BCH1`, `NOF1`, `NCS1`, `KAU1/2`):
   `scipy.io.loadmat` (MAT v5) or `h5py` (MAT v7.3) channel impulse-response matrices
   `h[n_snapshots, n_delays, n_channels]` or `h[n_snapshots, n_delays]`, carrier `fc`/`f0`,
   delay rate `fs_tau`/`fs`/`B`, snapshot rate `fs_t`, arrival delay peaks, plus
   `synthesize_watermark_ping_records(...)` to convolve any `gpusonar` LFM/HFM/CW waveform
   with a measured `1..4+` hydrophone $h(t, \\tau)$ matrix into standard `PingRecord`s.
3. `AirSAS` / `PICMUS` / generic `.h5` and `.npz`/`.npy` RF or SAS files:
   detects `sound_speed` in air (`~343 m/s`) vs water (`~1500 m/s`), sample rate, element
   count, and `fls --frames` vs `sas --image` vs raw-element `BpKernel` compatibility.
4. Blueprint Subsea `.oculus` (`0x4f53`) and SoundMetrics `.aris` (`0x00534c46`) binary headers:
   device part number (`M750d` / `M1200d` / `M3000d`), beam count (`48–512`), range sample
   count, range window, and `tools/calibrate_sim.py fls --frames` guidance.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import struct
import sys
from typing import Sequence
import wave

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

OCULUS_MAGIC = 0x4F53          # uint16 LE: bytes 0x53 ('S'), 0x4F ('O')
ARIS_MAGIC = 0x00534C46        # uint32 LE: bytes 'F', 'L', 'S', '\x00'
DDF_MAGIC = 0x00464444         # uint32 LE: bytes 'D', 'D', 'F', '\x00'

POPOTO_BAND_HZ = (18000.0, 38000.0)
POPOTO_CENTER_HZ = 23000.0

OCULUS_PART_NAMES = {
    1032: "Oculus M750d (750 kHz / 1.2 MHz)",
    1041: "Oculus M370s (375 kHz)",
    1042: "Oculus M1200d (1.2 MHz / 2.1 MHz)",
    1218: "Oculus M3000d (1.2 MHz / 3.0 MHz)",
}


def _fmt_float(value: float) -> str:
    """Format a float so PyYAML 1.1's plain SafeLoader always reads it as float, never str."""
    v = float(value)
    if not np.isfinite(v):
        return ".nan" if np.isnan(v) else (".inf" if v > 0 else "-.inf")
    if v == 0.0:
        return "0.0"
    av = abs(v)
    if 1.0e-3 <= av < 1.0e6:
        s = f"{v:.8f}".rstrip("0")
        return s + ("0" if s.endswith(".") else "")
    mant_str, exp_str = f"{v:.6e}".split("e")
    mant = mant_str.rstrip("0")
    if mant.endswith("."):
        mant += "0"
    exp_val = int(exp_str)
    sign = "+" if exp_val >= 0 else "-"
    return f"{mant}e{sign}{abs(exp_val)}"


def _classify_medium(sound_speed_m_s: float | None) -> str:
    if sound_speed_m_s is None or not np.isfinite(sound_speed_m_s):
        return "unknown"
    if 250.0 <= sound_speed_m_s <= 450.0:
        return "air"
    if 1350.0 <= sound_speed_m_s <= 1650.0:
        return "water"
    return "other"


# =================================================================================================
# 1. Multi-channel WAV inspector & YAML sidecar stub
# =================================================================================================

def generate_wav_sidecar_yaml(
    wav_filename: str,
    *,
    sample_rate_hz: float,
    n_channels: int,
    duration_s: float,
    bit_depth: int = 24,
    pitch_m: float = 0.027,
    array_id: str = "open_hydrophone_array",
    mode: str = "flank",
    sound_speed_m_s: float = 1500.0,
    water_depth_m: float = 50.0,
) -> str:
    """Emit a YAML sidecar valid for `gpusonar.sources.WavSource` and `tools/fit_noise.py`.

    All numbers are written in strict YAML-1.1 float/int form (no unsigned exponents such as
    `38.0e3` that plain PyYAML reads as strings).
    """
    nyq = 0.5 * float(sample_rate_hz)
    if nyq >= POPOTO_BAND_HZ[1] * 1.05:
        f_start, f_stop = 20000.0, 35000.0
    elif nyq > POPOTO_BAND_HZ[0] * 1.05:
        f_start = POPOTO_BAND_HZ[0]
        f_stop = min(POPOTO_BAND_HZ[1], round(0.92 * nyq, 1))
    else:
        f_start = round(0.20 * nyq, 1)
        f_stop = round(0.80 * nyq, 1)

    win_len = min(max(0.05, round(0.5 * duration_s, 4)), 1.5)
    first_ping = round(min(0.05, 0.1 * duration_s), 4)
    if first_ping + win_len > duration_s:
        first_ping = 0.0
        win_len = max(round(0.8 * duration_s, 4), 1.0 / float(sample_rate_hz))

    idx = np.arange(n_channels, dtype=float) - 0.5 * (n_channels - 1)
    elem_lines = [
        f"  - [{_fmt_float(x * pitch_m)}, 0.0, 0.0]"
        for x in idx
    ]
    adc_bits_line = f"adc_bits: {int(bit_depth)}\n" if bit_depth > 0 else ""

    lines = [
        f"# Generated by tools/open_data_inspect.py (edit geometry, sensitivity and ping times to match site)",
        f"array_id: {array_id}",
        f"mode: {mode}",
        f"file: {wav_filename}",
        f"sample_rate: {_fmt_float(sample_rate_hz)}",
        f"scale: 1.0",
        adc_bits_line.rstrip("\n") if adc_bits_line else "# float32 WAV: no integer adc_bits",
        f"hardware_gain_db: 0.0",
        f"elements:",
        *elem_lines,
        f"boresight: [0.0, 1.0, 0.0]",
        f"transmit:",
        f"  lever_arm: [0.0, 0.0, 0.3]",
        f"  waveform:",
        f"    type: lfm",
        f"    f_start: {_fmt_float(f_start)}",
        f"    f_stop: {_fmt_float(f_stop)}",
        f"    duration: 0.01",
        f"    window_alpha: 0.1",
        f"    source_level_db_rms: 190.0",
        f"pings:",
        f"  times: [{_fmt_float(first_ping)}]",
        f"  window: [0.0, {_fmt_float(win_len)}]",
        f"pose:",
        f"  position: [0.0, 0.0, 5.0]",
        f"  rpy: [0.0, 0.0, 0.0]",
        f"  velocity: [0.0, 0.0, 0.0]",
        f"environment:",
        f"  sound_speed: {_fmt_float(sound_speed_m_s)}",
        f"  temperature: 12.0",
        f"  salinity: 35.0",
        f"  water_depth: {_fmt_float(water_depth_m)}",
    ]
    return "\n".join(lines) + "\n"


def inspect_wav(
    path: Path,
    *,
    pitch_m: float = 0.027,
    popoto_center_hz: float = POPOTO_CENTER_HZ,
    popoto_band_hz: tuple[float, float] = POPOTO_BAND_HZ,
) -> dict:
    """Inspect a `.wav` file without loading multi-GB PCM payloads when standard PCM."""
    try:
        with wave.open(str(path), "rb") as wf:
            fs = float(wf.getframerate())
            n_channels = int(wf.getnchannels())
            n_samples = int(wf.getnframes())
            bit_depth = int(wf.getsampwidth() * 8)
            encoding = f"pcm_{bit_depth}"
    except wave.Error:
        from scipy.io import wavfile
        rate, data = wavfile.read(str(path), mmap=True)
        fs = float(rate)
        if data.ndim == 1:
            n_samples, n_channels = int(data.shape[0]), 1
        else:
            n_samples, n_channels = int(data.shape[0]), int(data.shape[1])
        bit_depth = int(data.dtype.itemsize * 8) if data.dtype.kind in ("i", "u") else 0
        encoding = str(data.dtype)

    duration_s = n_samples / fs if fs > 0 else 0.0
    nyquist_hz = 0.5 * fs
    lo_band, hi_band = float(popoto_band_hz[0]), float(popoto_band_hz[1])
    overlap_lo = lo_band
    overlap_hi = min(hi_band, nyquist_hz)
    has_overlap = overlap_hi > overlap_lo

    sidecar = generate_wav_sidecar_yaml(
        path.name,
        sample_rate_hz=fs,
        n_channels=n_channels,
        duration_s=duration_s,
        bit_depth=bit_depth,
        pitch_m=pitch_m,
    )
    tools = ["tools/fit_noise.py", "gpusonar.sources.WavSource"]
    if n_channels >= 2:
        tools.append("tools/sonar_live.py (via WAV sidecar)")

    return {
        "path": str(path),
        "kind": "wav",
        "encoding": encoding,
        "sample_rate_hz": fs,
        "nyquist_hz": nyquist_hz,
        "n_channels": n_channels,
        "n_samples": n_samples,
        "duration_s": duration_s,
        "bit_depth": bit_depth,
        "popoto_center_hz": float(popoto_center_hz),
        "covers_popoto_23khz": bool(nyquist_hz > float(popoto_center_hz)),
        "covers_popoto_full_band_18_38khz": bool(nyquist_hz >= hi_band),
        "popoto_band_overlap_hz": [overlap_lo, overlap_hi] if has_overlap else [],
        "compatible_tools": tools,
        "sidecar_yaml": sidecar,
    }


# =================================================================================================
# 2. FFI Watermark / UACR `.mat` inspector & PingRecord synthesizer
# =================================================================================================

def _scalar_float(mapping: dict, keys: Sequence[str], default: float | None = None) -> float | None:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            arr = np.asarray(mapping[k]).ravel()
            if arr.size >= 1:
                return float(arr[0])
    return default


def load_watermark_mat(path: str | Path, *, h_axes: str = "auto"):
    """Load a Watermark `.mat` file (or directory of per-hydrophone `.mat` files) as a
    `gpusonar.sim.channel_replay.TimeVaryingChannel` (`h` shape `[n_time, n_receivers, n_delay]`).

    Supports:
    - 3-D `h[n_snapshots, n_delays, n_channels]` (SIMO Watermark `BCH1`-style 4-hydrophone `.mat`),
    - 2-D `h[n_snapshots, n_delays]` (single-hydrophone Watermark `.mat`),
    - Directory of `*.mat` files sharing `(n_snapshots, n_delays)`, stacked along the channel axis,
    - UACR `h_hat` files (`load_uacr`).
    """
    from gpusonar.sim import channel_replay as cr
    import h5py

    p = Path(path)
    if p.is_dir():
        mats = sorted(p.glob("*.mat"))
        if not mats:
            mats = sorted(p.rglob("*.mat"))
        if not mats:
            raise FileNotFoundError(f"no .mat files found under {p}")
        chans = [load_watermark_mat(m, h_axes=h_axes) for m in mats]
        n_t = min(c.n_time for c in chans)
        n_d = min(c.n_delay for c in chans)
        h_stack = np.concatenate([c.h[:n_t, :, :n_d] for c in chans], axis=1)
        base = chans[0]
        return cr.TimeVaryingChannel(
            h=h_stack,
            fs_time=base.fs_time,
            fs_delay=base.fs_delay,
            fc=base.fc,
            meta={**base.meta, "stacked_files": len(mats)},
            name=p.name,
        )

    if h5py.is_hdf5(str(p)):
        with h5py.File(str(p), "r") as f:
            if "h_hat" in f:
                return cr.load_uacr(str(p))
            raw = np.asarray(f["h"])
            h_arr = raw["real"] + 1j * raw["imag"] if raw.dtype.names else raw.astype(np.complex128)
            meta_map = {k: np.asarray(f[k]) for k in f.keys() if k != "h" and isinstance(f[k], h5py.Dataset)}
    else:
        from scipy.io import loadmat
        m = loadmat(str(p), squeeze_me=False)
        if "h_hat" in m:
            return cr.load_uacr(str(p))
        if "h" not in m:
            raise KeyError(f"{p}: expected impulse-response variable 'h' (Watermark) or 'h_hat' (UACR)")
        h_arr = np.asarray(m["h"], dtype=np.complex128)
        if h_arr.ndim == 3 and h_arr.shape[-1] == 1:
            pass  # explicit [n_snapshots, n_delays, 1]
        meta_map = {k: v for k, v in m.items() if not k.startswith("__") and k != "h"}

    if h_arr.ndim == 2:
        # [n_snapshots, n_delays] -> [n_time, 1, n_delay]
        h_tmk = h_arr[:, None, :]
    elif h_arr.ndim == 3:
        if h_axes == "time_rx_delay":
            h_tmk = h_arr
        elif h_axes in ("snapshot_delay_channel", "auto"):
            # Watermark multi-hydrophone convention: [n_snapshots, n_delays, n_channels]
            if h_axes == "auto" and h_arr.shape[1] <= 16 < h_arr.shape[2]:
                # Already [n_time, n_receivers, n_delay]
                h_tmk = h_arr
            else:
                h_tmk = np.moveaxis(h_arr, (0, 1, 2), (0, 2, 1))
        else:
            raise ValueError(f"unknown h_axes {h_axes!r}")
    else:
        raise ValueError(f"{p}: unsupported 'h' rank {h_arr.ndim} (shape {h_arr.shape})")

    fc = _scalar_float(meta_map, ("fc", "f0", "center_frequency"))
    bw = _scalar_float(meta_map, ("B", "bandwidth", "bw"))
    fs_delay = _scalar_float(meta_map, ("fs_tau", "fs_delay", "fs"), default=bw)
    if bw is None:
        bw = fs_delay
    fs_time = _scalar_float(meta_map, ("fs_t", "fs_time"), default=10.0)
    v0 = _scalar_float(meta_map, ("V0", "v0"), default=0.0)
    if fc is None or fs_delay is None:
        raise KeyError(f"{p}: Watermark .mat requires carrier ('fc'/'f0') and delay rate ('fs_tau'/'fs'/'B')")

    meta = {"V0": float(v0), "bandwidth_hz": float(bw), "sounder": "correlative"}
    for opt_key in ("range_m", "water_depth_m", "rx_depths_m", "tx_depth_m"):
        val = meta_map.get(opt_key)
        if val is not None:
            meta[opt_key] = np.asarray(val, dtype=float).ravel().tolist()

    return cr.TimeVaryingChannel(
        h=np.ascontiguousarray(h_tmk, dtype=np.complex128),
        fs_time=float(fs_time),
        fs_delay=float(fs_delay),
        fc=float(fc),
        meta=meta,
        name=p.stem,
    )


def inspect_mat(path: Path) -> dict:
    """Inspect a Watermark or UACR `.mat` file (or directory of `.mat` soundings)."""
    ch = load_watermark_mat(path)
    bw = float(ch.meta.get("bandwidth_hz", ch.fs_delay))
    band_lo, band_hi = ch.fc - 0.5 * bw, ch.fc + 0.5 * bw
    mean_power = (np.abs(ch.h) ** 2).mean(axis=0)  # [M, K]
    peak_bins = np.argmax(mean_power, axis=1)
    peak_delays_ms = [float(b / ch.fs_delay * 1.0e3) for b in peak_bins]

    in_popoto_active = (band_hi >= 10000.0) and (band_lo <= POPOTO_BAND_HZ[1])
    in_popoto_18_38 = (band_hi >= POPOTO_BAND_HZ[0]) and (band_lo <= POPOTO_BAND_HZ[1])

    return {
        "path": str(path),
        "kind": "watermark_mat",
        "name": ch.name,
        "n_snapshots": ch.n_time,
        "n_delays": ch.n_delay,
        "n_channels": ch.n_receivers,
        "fs_time_hz": ch.fs_time,
        "fs_delay_hz": ch.fs_delay,
        "fc_hz": ch.fc,
        "bandwidth_hz": bw,
        "band_hz": [band_lo, band_hi],
        "duration_s": ch.duration,
        "delay_span_ms": float(ch.n_delay / ch.fs_delay * 1.0e3),
        "strongest_arrival_delay_ms": peak_delays_ms,
        "overlaps_popoto_10_38khz": bool(in_popoto_active),
        "overlaps_popoto_18_38khz": bool(in_popoto_18_38),
        "compatible_tools": [
            "tools.open_data_inspect.synthesize_watermark_ping_records",
            "gpusonar.sim.channel_replay.replay",
            "tools/channel_watermark.py",
        ],
    }


def _eval_analytic_pulse(
    waveform_type: str,
    f_start_hz: float,
    f_stop_hz: float,
    duration_s: float,
    sample_rate_hz: float,
    window_alpha: float = 0.1,
) -> np.ndarray:
    """Real passband unit-peak pulse matching `libs/core/include/sonar/core/waveform.hpp`."""
    n = max(2, int(round(duration_s * sample_rate_hz)))
    u = np.arange(n, dtype=np.float64) / sample_rate_hz
    x = np.clip(u / duration_s, 0.0, 1.0)
    if window_alpha <= 0.0:
        env = np.ones_like(x)
    else:
        edge = 0.5 * window_alpha
        env = np.ones_like(x)
        lo = x < edge
        hi = x > (1.0 - edge)
        env[lo] = 0.5 * (1.0 - np.cos(np.pi * x[lo] / edge))
        env[hi] = 0.5 * (1.0 - np.cos(np.pi * (1.0 - x[hi]) / edge))

    kind = waveform_type.lower()
    if kind == "cw":
        phase_cycles = f_start_hz * u
    elif kind == "lfm":
        k = (f_stop_hz - f_start_hz) / duration_s
        phase_cycles = (f_start_hz + 0.5 * k * u) * u
    elif kind == "hfm":
        k = (1.0 / f_stop_hz - 1.0 / f_start_hz) / duration_s
        xu = k * f_start_hz * u
        phase_cycles = np.where(np.abs(xu) < 1.0e-12, f_start_hz * u * (1.0 - 0.5 * xu), np.log1p(xu) / k)
    else:
        raise ValueError(f"unsupported waveform_type {waveform_type!r} (expected 'lfm', 'hfm', or 'cw')")
    return env * np.cos(2.0 * np.pi * phase_cycles)


def _choose_rational_sample_rate(fs_delay: float, f_top: float, requested_hz: float | None) -> float:
    if requested_hz is not None:
        r = Fraction(requested_hz / fs_delay).limit_denominator(4096)
        if abs(float(r) * fs_delay / requested_hz - 1.0) <= 1.0e-6:
            return float(requested_hz)
    target = max(100000.0, 4.0 * f_top) if requested_hz is None else float(requested_hz)
    mult = max(2, int(np.ceil(target / fs_delay)))
    return float(mult * fs_delay)


def synthesize_watermark_ping_records(
    mat_or_channel,
    *,
    n_channels: int | None = None,
    waveform_type: str = "lfm",
    f_start_hz: float | None = None,
    f_stop_hz: float | None = None,
    pulse_duration_s: float = 0.02,
    window_alpha: float = 0.1,
    sample_rate_hz: float | None = None,
    ping_times_s: Sequence[float] = (0.0,),
    noise_rms: float = 0.0,
    noise_model=None,
    sound_speed_m_s: float = 1500.0,
    water_depth_m: float = 20.0,
    rx_positions_m: np.ndarray | None = None,
    tx_lever_arm_m: Sequence[float] = (0.0, 0.0, 0.0),
    array_id: str = "popoto_watermark_4ch",
    seed: int = 0,
) -> list:
    """Convolve a `gpusonar` LFM/HFM/CW pulse with a Watermark $h(t, \\tau)$ matrix to emit
    standard `core.PingRecord`s for `1..4+` hydrophones.

    When passed through `gpusonar.recon.prepare(records)` (`core.to_baseband` +
    `core.pulse_compress`), each causal tap at delay $\\tau_k$ in $h_m(t, \\tau)$ compresses to a
    peak at sample time $\\tau_k$ on channel $m$, preserving real-ocean multipath, surface
    Doppler spreading, and inter-hydrophone arrival delays.
    """
    from gpusonar import _gpusonar as core
    from gpusonar.sim import channel_replay as cr

    ch = mat_or_channel if isinstance(mat_or_channel, cr.TimeVaryingChannel) else load_watermark_mat(mat_or_channel)
    m_use = ch.n_receivers if n_channels is None else min(int(n_channels), ch.n_receivers)
    if m_use < 1:
        raise ValueError("n_channels must be at least 1")
    rx_idx = list(range(m_use))

    bw = float(ch.meta.get("bandwidth_hz", ch.fs_delay))
    if f_start_hz is None or f_stop_hz is None:
        if waveform_type.lower() == "cw":
            f0 = f1 = ch.fc
        else:
            half_sweep = 0.4 * bw
            f0, f1 = ch.fc - half_sweep, ch.fc + half_sweep
    else:
        f0, f1 = float(f_start_hz), float(f_stop_hz)

    fs = _choose_rational_sample_rate(ch.fs_delay, max(f0, f1), sample_rate_hz)
    x_tx = _eval_analytic_pulse(waveform_type, f0, f1, pulse_duration_s, fs, window_alpha=window_alpha)

    if rx_positions_m is not None:
        pos = np.asarray(rx_positions_m, dtype=float)
        if pos.shape != (m_use, 3):
            raise ValueError(f"rx_positions_m must have shape ({m_use}, 3), got {pos.shape}")
    elif "rx_depths_m" in ch.meta and len(ch.meta["rx_depths_m"]) >= m_use:
        depths = ch.meta["rx_depths_m"][:m_use]
        pos = np.array([[0.0, 0.0, float(z)] for z in depths], dtype=float)
    else:
        pitch = 0.5 * sound_speed_m_s / ch.fc
        idx = np.arange(m_use, dtype=float) - 0.5 * (m_use - 1)
        pos = np.column_stack([idx * pitch, np.zeros(m_use), np.zeros(m_use)])

    wf_enum = {
        "cw": core.WaveformType.Cw,
        "lfm": core.WaveformType.Lfm,
        "hfm": core.WaveformType.Hfm,
    }[waveform_type.lower()]

    rng = np.random.default_rng(seed)
    records = []
    for seq, t_start in enumerate(ping_times_s):
        y = cr.replay(ch, x_tx, fs, receivers=rx_idx, start=float(t_start), baseband=False)
        if noise_model is not None:
            y = y + noise_model.generate(y.shape[1], rng)[:m_use]
        if noise_rms > 0.0:
            y = y + float(noise_rms) * rng.standard_normal(y.shape)

        rec = core.PingRecord()
        s = rec.samples
        s.kind = core.SampleKind.RealPassband
        s.array = np.ascontiguousarray(y, dtype=np.float32)
        s.sample_rate = fs
        s.center_frequency = 0.5 * (f0 + f1)
        s.start_time = 0.0
        rec.samples = s

        w = rec.transmit.waveform
        w.type = wf_enum
        w.f_start = f0
        w.f_stop = f1
        w.duration = float(pulse_duration_s)
        w.window_alpha = float(window_alpha)
        w.amplitude = 1.0
        w.source_level_db = float("nan")
        tx = rec.transmit
        tx.waveform = w
        tx.kind = core.TransmitKind.Point
        tx.time_ns = int(round(float(t_start) * 1.0e9))
        rec.transmit = tx

        geo = rec.geometry
        pose = core.Pose()
        pose.position = (0.0, 0.0, 0.0)
        pose.rpy = (0.0, 0.0, 0.0)
        geo.rx_pose = pose
        geo.tx_pose = pose
        elems = []
        for m in range(m_use):
            e = core.Element()
            e.lever_arm = tuple(float(v) for v in pos[m])
            e.boresight = (0.0, 1.0, 0.0)
            e.beamwidth_az = float("nan")
            e.beamwidth_el = float("nan")
            elems.append(e)
        geo.rx = elems
        txe = core.Element()
        txe.lever_arm = tuple(float(v) for v in tx_lever_arm_m)
        txe.boresight = (0.0, 1.0, 0.0)
        txe.beamwidth_az = float("nan")
        txe.beamwidth_el = float("nan")
        geo.tx = txe
        rec.geometry = geo

        env = rec.environment
        env.sound_speed = float(sound_speed_m_s)
        env.water_depth = float(water_depth_m)
        rec.environment = env

        rec.set_default_channel_tables()
        meta = rec.metadata
        meta.array_id = array_id
        meta.mode = core.Mode.Flank
        meta.sequence = int(seq)
        meta.extra_json = json.dumps({
            "source": "watermark_replay",
            "channel_name": ch.name,
            "ping_start_s": float(t_start),
        })
        rec.metadata = meta
        records.append(rec)

    return records


# =================================================================================================
# 3. AirSAS / PICMUS / generic `.h5` and `.npz`/`.npy` RF & SAS inspector
# =================================================================================================

def _walk_h5_scalars_and_shapes(group, prefix: str = "") -> tuple[dict[str, float], dict[str, tuple]]:
    import h5py
    scalars: dict[str, float] = {}
    shapes: dict[str, tuple] = {}
    for k, item in group.items():
        path = f"{prefix}/{k}" if prefix else k
        if isinstance(item, h5py.Dataset):
            shapes[path] = tuple(int(d) for d in item.shape)
            if item.size == 1 and item.dtype.kind in ("f", "i", "u"):
                scalars[path] = float(np.asarray(item[()]).ravel()[0])
        elif isinstance(item, h5py.Group):
            for ak, av in item.attrs.items():
                arr = np.asarray(av)
                if arr.size == 1 and arr.dtype.kind in ("f", "i", "u"):
                    scalars[f"{path}@{ak}"] = float(arr.ravel()[0])
            sub_s, sub_sh = _walk_h5_scalars_and_shapes(item, path)
            scalars.update(sub_s)
            shapes.update(sub_sh)
    return scalars, shapes


def inspect_h5(path: Path) -> dict:
    """Inspect `gpusonar` container `.h5`, `PICMUS` zea-HDF5, `AirSAS` `.h5`, or generic RF `.h5`."""
    import h5py

    with h5py.File(str(path), "r") as f:
        schema = f.attrs.get("schema_name")
        if isinstance(schema, bytes):
            schema = schema.decode("utf-8", errors="replace")
        if schema == "gpusonar.record":
            pings = sorted(f["pings"].keys()) if "pings" in f else []
            c = None
            fs = None
            n_ch = None
            if pings:
                p0 = f["pings"][pings[0]]
                n_ch = int(p0.attrs.get("n_channels", 0))
                fs = float(p0.attrs.get("sample_rate", 0.0))
                if "environment" in p0 and "sound_speed" in p0["environment"].attrs:
                    c = float(p0["environment"].attrs["sound_speed"])
            return {
                "path": str(path),
                "kind": "gpusonar_record_h5",
                "n_pings": len(pings),
                "n_channels": n_ch,
                "sample_rate_hz": fs,
                "sound_speed_m_s": c,
                "medium": _classify_medium(c),
                "compatible_tools": [
                    "tools/calibrate_sim.py fls --log",
                    "tools/sonar_live.py --replay",
                    "tools/fit_noise.py",
                ],
            }

        if "tracks" in f and "probe" in f:
            t0 = next(iter(f["tracks"].values()))
            scan = t0["scan"]
            raw_shape = tuple(int(d) for d in t0["data"]["raw_data"].shape)
            fs = float(np.asarray(scan["sampling_frequency"][()]).ravel()[0])
            fc = float(np.asarray(scan["center_frequency"][()]).ravel()[0])
            c = float(np.asarray(scan["sound_speed"][()]).ravel()[0])
            n_el = int(f["probe"]["probe_geometry"].shape[0])
            return {
                "path": str(path),
                "kind": "picmus_h5",
                "sample_rate_hz": fs,
                "center_frequency_hz": fc,
                "sound_speed_m_s": c,
                "medium": _classify_medium(c),
                "n_elements": n_el,
                "raw_data_shape": list(raw_shape),
                "compatible_tools": ["gpusonar.sources.PicmusSource", "core.backproject"],
            }

        if "h_hat" in f or "h" in f:
            return inspect_mat(path)

        scalars, shapes = _walk_h5_scalars_and_shapes(f)
        for ak, av in f.attrs.items():
            arr = np.asarray(av)
            if arr.size == 1 and arr.dtype.kind in ("f", "i", "u"):
                scalars[f"@{ak}"] = float(arr.ravel()[0])

        def _find_scalar(candidates: Sequence[str]) -> float | None:
            for cand in candidates:
                for key, val in scalars.items():
                    leaf = key.split("/")[-1].split("@")[-1].lower()
                    if leaf == cand.lower():
                        return val
            return None

        c = _find_scalar(("sound_speed", "c", "speed_of_sound", "sound_speed_m_s"))
        temp_c = _find_scalar(("temperature", "temp_c", "temperature_c"))
        if c is None and temp_c is not None and 10.0 <= temp_c <= 40.0:
            # Dry-air speed of sound estimate when AirSAS stores room temperature in Celsius
            if any("mic" in k.lower() or "airsas" in k.lower() or "speaker" in k.lower() for k in shapes):
                c = 331.3 * float(np.sqrt(1.0 + temp_c / 273.15))

        fs = _find_scalar(("fs", "sample_rate", "sampling_frequency", "sample_rate_hz"))
        fc = _find_scalar(("fc", "f0", "center_frequency", "f_center"))
        n_el = None
        for key, sh in shapes.items():
            leaf = key.split("/")[-1].lower()
            if leaf in ("rx_coords", "rx_positions", "elements", "probe_geometry", "mic_positions") and len(sh) == 2:
                n_el = sh[0] if sh[1] == 3 else sh[1]
                break
        if n_el is None:
            chan_groups = [k for k in f.keys() if k.lower().startswith(("ch", "rx", "mic", "channel"))]
            if chan_groups:
                n_el = len(chan_groups)

        medium = _classify_medium(c)
        kind = "airsas_h5" if medium == "air" else "rf_or_sas_h5"
        notes = []
        if medium == "air":
            notes.append(
                "In-air ultrasonic SAS detected (~343 m/s): set record.environment.sound_speed = 343.0 "
                "and use gpusonar.environment.resolve({'sound_speed': 343.0}, strict=False) for twin simulations."
            )
        return {
            "path": str(path),
            "kind": kind,
            "medium": medium,
            "sound_speed_m_s": c,
            "sample_rate_hz": fs,
            "center_frequency_hz": fc,
            "wavelength_m": (c / fc) if (c and fc and fc > 0) else None,
            "n_elements": n_el,
            "datasets": {k: list(v) for k, v in list(shapes.items())[:24]},
            "notes": notes,
            "compatible_tools": [
                "recon.sas_image",
                "motion.estimate_motion",
                "simcal.calibrate_sas_image",
            ],
        }


def inspect_npz_or_npy(path: Path) -> dict:
    """Inspect `.npz` (`fls --frames`, `AirSAS`/RF arrays) or `.npy` (`sas --image` power/SLC)."""
    if path.suffix.lower() == ".npy":
        arr = np.load(str(path), mmap_mode="r")
        is_complex = bool(np.iscomplexobj(arr))
        return {
            "path": str(path),
            "kind": "sas_slc_npy" if is_complex else "sas_intensity_npy",
            "shape": [int(d) for d in arr.shape],
            "dtype": str(arr.dtype),
            "is_complex_slc": is_complex,
            "compatible_tools": ["tools/calibrate_sim.py sas --image"],
        }

    with np.load(str(path), allow_pickle=False) as z:
        keys = sorted(z.files)
        shapes = {k: [int(d) for d in z[k].shape] for k in keys}
        if {"intensity", "ranges", "bearings_deg"} <= set(keys) or {"intensity", "ranges", "bearings_rad"} <= set(keys):
            return {
                "path": str(path),
                "kind": "fls_frames_npz",
                "keys": keys,
                "shapes": shapes,
                "n_frames": int(z["intensity"].shape[0]) if z["intensity"].ndim == 3 else 1,
                "range_span_m": [float(z["ranges"][0]), float(z["ranges"][-1])],
                "compatible_tools": ["tools/calibrate_sim.py fls --frames"],
            }
        c = float(np.asarray(z["sound_speed"]).ravel()[0]) if "sound_speed" in z else None
        fs = float(np.asarray(z["fs" if "fs" in z else "sample_rate"]).ravel()[0]) if ("fs" in z or "sample_rate" in z) else None
        medium = _classify_medium(c)
        return {
            "path": str(path),
            "kind": "airsas_npz" if medium == "air" else "generic_npz",
            "medium": medium,
            "sound_speed_m_s": c,
            "sample_rate_hz": fs,
            "keys": keys,
            "shapes": shapes,
            "compatible_tools": ["recon.sas_image", "simcal.calibrate_sas_image"],
        }


# =================================================================================================
# 4. Blueprint Subsea `.oculus` (`0x4f53`) and SoundMetrics `.aris` (`0x00534c46`) binary headers
# =================================================================================================

def inspect_oculus(path: Path) -> dict:
    """Inspect a Blueprint Subsea `.oculus` file by scanning for `OculusMessageHeader` (`0x4f53`)."""
    with open(path, "rb") as f:
        head = f.read(65536)
    if len(head) < 16:
        raise ValueError(f"{path}: file shorter than 16-byte OculusMessageHeader")

    sync = struct.pack("<H", OCULUS_MAGIC)
    offset = -1
    search_from = 0
    while True:
        idx = head.find(sync, search_from)
        if idx < 0 or idx + 16 > len(head):
            break
        oculus_id, src_id, dst_id, msg_id, msg_ver, payload_size, part_num = struct.unpack_from("<HHHHHIH", head, idx)
        if msg_id in (0x0023, 0x0022, 0x0015, 0x0001, 0x0080) or idx == 0:
            offset = idx
            break
        search_from = idx + 2

    if offset < 0:
        raise ValueError(f"{path}: Oculus magic 0x4f53 not found in first 64 KiB")

    oculus_id, src_id, dst_id, msg_id, msg_ver, payload_size, part_num = struct.unpack_from("<HHHHHIH", head, offset)
    info = {
        "path": str(path),
        "kind": "oculus_raw",
        "header_offset_bytes": offset,
        "magic_hex": f"0x{oculus_id:04x}",
        "msg_id_hex": f"0x{msg_id:04x}",
        "msg_version": int(msg_ver),
        "payload_size_bytes": int(payload_size),
        "part_number": int(part_num),
        "model": OCULUS_PART_NAMES.get(int(part_num), f"Oculus part {part_num}"),
        "matched_gpusonar_config": "fls_750k" if int(part_num) == 1032 else "fls_400k / custom",
        "levels_mode": "relative",
        "compatible_tools": [
            "simcal.observe_frames (export polar intensity [frame, range, bearing] to .npz)",
            "tools/calibrate_sim.py fls --frames --anchor boundary:0",
        ],
    }
    return info


def inspect_aris(path: Path) -> dict:
    """Inspect a SoundMetrics `.aris` (`0x00534c46`) or DIDSON `.ddf` (`0x00464444`) header."""
    with open(path, "rb") as f:
        head = f.read(64)
    if len(head) < 48:
        raise ValueError(f"{path}: file shorter than 48-byte ARIS header prefix")

    magic = struct.unpack_from("<I", head, 0)[0]
    if magic == DDF_MAGIC:
        return {
            "path": str(path),
            "kind": "didson_ddf",
            "magic_hex": f"0x{magic:08x}",
            "levels_mode": "relative",
            "compatible_tools": ["tools/calibrate_sim.py fls --frames --anchor boundary:0"],
        }
    if magic != ARIS_MAGIC:
        raise ValueError(f"{path}: expected ARIS magic 0x00534c46, got 0x{magic:08x}")

    (
        version,
        frame_count,
        frame_rate,
        high_res,
        num_beams,
        sample_rate,
        samples_per_channel,
        receiver_gain_db,
        window_start_m,
        window_length_m,
        reverse,
        serial_number,
    ) = struct.unpack_from("<IIIIIfIIffII", head, 0)

    return {
        "path": str(path),
        "kind": "aris_raw",
        "magic_hex": f"0x{version:08x}",
        "frame_count": int(frame_count),
        "frame_rate_fps": int(frame_rate),
        "high_resolution_mode": bool(high_res),
        "num_beams": int(num_beams),
        "sample_rate_hz": float(sample_rate),
        "samples_per_beam": int(samples_per_channel),
        "receiver_gain_db": int(receiver_gain_db),
        "window_start_m": round(float(window_start_m), 6),
        "window_length_m": round(float(window_length_m), 6),
        "range_span_m": [round(float(window_start_m), 6), round(float(window_start_m + window_length_m), 6)],
        "inverted_mount": bool(reverse),
        "serial_number": int(serial_number),
        "levels_mode": "relative (acoustic lens forms beams in hardware; no raw element phase)",
        "compatible_tools": [
            "simcal.observe_frames (polar [frame, range, beam] intensity)",
            "tools/calibrate_sim.py fls --frames --anchor boundary:0",
        ],
    }


# =================================================================================================
# Top-level dispatcher & CLI
# =================================================================================================

def inspect_path(
    path: str | Path,
    *,
    pitch_m: float = 0.027,
    popoto_center_hz: float = POPOTO_CENTER_HZ,
    popoto_band_hz: tuple[float, float] = POPOTO_BAND_HZ,
) -> dict:
    """Auto-detect and summarize a local open-dataset file or directory."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p}: does not exist")

    if p.is_dir():
        if any(p.glob("*.mat")) or any(p.rglob("*.mat")):
            return inspect_mat(p)
        wavs = sorted(p.glob("*.wav"))
        if wavs:
            first = inspect_wav(wavs[0], pitch_m=pitch_m, popoto_center_hz=popoto_center_hz, popoto_band_hz=popoto_band_hz)
            first["directory_wav_count"] = len(wavs)
            return first
        raise ValueError(f"{p}: directory contains no recognized .mat or .wav files")

    suffix = p.suffix.lower()
    if suffix == ".wav":
        return inspect_wav(p, pitch_m=pitch_m, popoto_center_hz=popoto_center_hz, popoto_band_hz=popoto_band_hz)
    if suffix == ".mat":
        return inspect_mat(p)
    if suffix in (".h5", ".hdf5", ".uff"):
        return inspect_h5(p)
    if suffix in (".npz", ".npy"):
        return inspect_npz_or_npy(p)
    if suffix == ".oculus":
        return inspect_oculus(p)
    if suffix in (".aris", ".ddf"):
        return inspect_aris(p)

    # Fallback to magic-byte inspection when extension is non-standard
    with open(p, "rb") as f:
        head = f.read(16)
    if len(head) >= 4 and head[:4] == b"RIFF":
        return inspect_wav(p, pitch_m=pitch_m, popoto_center_hz=popoto_center_hz, popoto_band_hz=popoto_band_hz)
    if len(head) >= 4 and struct.unpack_from("<I", head, 0)[0] in (ARIS_MAGIC, DDF_MAGIC):
        return inspect_aris(p)
    if len(head) >= 2 and struct.unpack_from("<H", head, 0)[0] == OCULUS_MAGIC:
        return inspect_oculus(p)
    raise ValueError(f"{p}: unrecognized open-dataset file format")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("path", help="local open-dataset file or directory (.wav, .mat, .h5, .npz, .npy, .oculus, .aris)")
    ap.add_argument("--format", choices=("json", "yaml"), default="json", help="summary output format (default: json)")
    ap.add_argument("--sidecar-out", default=None, metavar="FILE.yaml", help="write generated WAV sidecar YAML stub to FILE.yaml")
    ap.add_argument("--pitch-m", type=float, default=0.027, help="element spacing (m) for generated WAV sidecar (default: 0.027)")
    ap.add_argument("--popoto-center-hz", type=float, default=POPOTO_CENTER_HZ, help="Popoto centre frequency check in Hz (default: 23000)")
    ap.add_argument("--popoto-band-hz", default="18000,38000", help="Popoto band check LO,HI in Hz (default: 18000,38000)")
    args = ap.parse_args(argv)

    lo_str, _, hi_str = args.popoto_band_hz.partition(",")
    band = (float(lo_str), float(hi_str))
    summary = inspect_path(
        args.path,
        pitch_m=args.pitch_m,
        popoto_center_hz=args.popoto_center_hz,
        popoto_band_hz=band,
    )
    if args.sidecar_out and "sidecar_yaml" in summary:
        Path(args.sidecar_out).write_text(summary["sidecar_yaml"], encoding="utf-8")

    if args.format == "json":
        print(json.dumps(summary, indent=2))
    else:
        print(yaml.safe_dump(summary, sort_keys=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
