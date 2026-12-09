"""Calibrating the simulator to real data (not to be confused with calibrate.py, which
estimates an array's channel errors).

Four kinds of real data, four paths:

1. Forward-looking sonar log (`calibrate_fls`, plus our own vendor-format readers
   `read_oculus_frames` and `read_aris_frames`, display/TVG inversion
   `observe_tvg_corrected_frames`, and first-bottom-return geometry check
   `check_fls_bottom_onset`). A real log's background is the sum of what each boundary
   scatters back and of noise. The simulator's output is linear in each of those: twice
   the scattering strength gives twice the power at every range. So each contribution is
   simulated on its own, through the same imaging as the log, and the log's range profile
   is fitted as a non-negative sum of the simulated profiles:

       observed(r) = sum_k a_k boundary_k(r) + b noise(r)

       10 log10(a_k)   how many dB boundary k's strength must move (`offset_db` in the scenario)
       10 log10(b)     how many dB the ambient noise level must move

   With absolute levels (raw element data in ping records with the true gains, source level
   and sensitivity in the sonar config) those are absolute corrections. With relative levels
   (an unknown overall gain, as in most exported imagery) only the differences between them
   mean anything; one term is held where the scenario has it (`anchor`) and the others are
   moved relative to it. What a log cannot tell is reported, not guessed: a contribution that
   never reaches a tenth of the profile anywhere is marked unconstrained.

2. Sparse active hydrophone logs (`calibrate_hydrophones`, `observe_hydrophone_records`,
   `estimate_hydrophone_multipath_geometry`, `compute_pairwise_coherence`). For 1..N
   hydrophones (e.g. a 4-channel recorder in `.h5` or `.wav` + sidecar `.yaml`) where
   narrow horizontal fan beamforming is impossible, each channel is matched-filtered
   without spatial beamforming and reduced to a multi-ping, multi-channel Rayleigh-unbiased
   median intensity curve I_obs(r). Simulated basis runs on the exact N-hydrophone subset
   fit boundary `offset_db` and `ambient_noise.level_db` via NNLS, alongside early-multipath
   (surface/bottom bounce) depth checks and pairwise diffuse `sinc(2 f d / c)` coherence
   and GCC-PHAT echo TDOA diagnostics.

3. Sparse passive hydrophone logs (`calibrate_passive_hydrophones`). Wraps
   `gpusonar.sim.noise_fit.fit` on 1..N hydrophones, solves broadband GCC-PHAT time-delays
   across all M(M-1)/2 baselines to detect and localize any dominant directional radiator
   (e.g. a passing vessel), projects the cross-spectral matrix orthogonal to a detected
   directional source so ambient noise level/slope are unbiased, and reports excess
   broadband/tonal level for `sources:` `ship_signature` (`D-305`) placement.

4. SAS image (`calibrate_sas_image`). Exported SAS images are relative and usually flattened
   in range, so the range profile says little. What survives is texture: the speckle of the
   bare seabed tells how many scatterers share a resolution cell, and the depth of the
   shadows tells how far the noise and sidelobe floor lies below the seabed.

None of the background methods invent scene targets: they set the acoustic background and
check that the configured geometry agrees with the arrivals in the data.
"""

from __future__ import annotations

import copy
import json
import os
import re
import struct
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import median_filter
from scipy.optimize import nnls

from . import _gpusonar as core
from . import recon
from .acoustics import NOMINAL_SOUND_SPEED
from .config import _Loader, deep_merge, dump_yaml, load_scenario_config, load_sonar_config


# --- YAML number sanitiser (YAML 1.1 requires dot + signed exponent, e.g. 3.8e+4) -----------------

_SCI_NO_DOT = re.compile(r"(?<![A-Za-z0-9_.])([-+]?\d+)[eE]([-+]?\d+)\b")
_SCI_NO_SIGN = re.compile(r"(?<![A-Za-z0-9_])([-+]?\d+\.\d+)[eE](\d+)\b")


def _to_builtin(obj):
    """Recursively convert NumPy scalars and arrays to plain Python types for YAML/JSON."""
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_to_builtin(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if np.isnan(v) or np.isinf(v):
            return v
        return v
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def format_overrides_yaml(overrides: dict) -> str:
    """Serialise scenario overrides to YAML with strict YAML 1.1 `1.0e+03` scientific floats."""
    text = dump_yaml(_to_builtin(overrides))

    def _fix_no_dot(m: re.Match) -> str:
        mant, exp = m.group(1), m.group(2)
        if exp[0] not in "+-":
            exp = "+" + exp
        return f"{mant}.0e{exp}"

    text = _SCI_NO_DOT.sub(_fix_no_dot, text)
    text = _SCI_NO_SIGN.sub(r"\1e+\2", text)
    return text


# --- forward-looking sonar ----------------------------------------------------------------------

@dataclass
class FlsObservation:
    """The background of a log: median power against range, over bearings and pings."""
    ranges: np.ndarray
    profile: np.ndarray
    bearings: np.ndarray
    levels: str = "absolute"                   # or "relative": an unknown gain multiplies everything
    pings: int = 0
    frames: np.ndarray | None = field(repr=False, default=None)


def _profile(power: np.ndarray, ranges: np.ndarray, bins: int):
    """Median over bearings (robust to targets), then mean within `bins` range bins."""
    med = np.median(power, axis=1)
    bins_eff = max(1, min(int(bins), len(ranges)))
    n = len(ranges) // bins_eff * bins_eff
    return ranges[:n].reshape(bins_eff, -1).mean(axis=1), med[:n].reshape(bins_eff, -1).mean(axis=1)


def observe_records(records, ranges, bearings_rad, *, levels: str = "absolute", bins: int = 120,
                    window: str = "hann", backend=core.Backend.Host) -> FlsObservation:
    """Image each ping onto range x bearing and reduce it to a range profile."""
    ranges, bearings = np.asarray(ranges, dtype=float), np.asarray(bearings_rad, dtype=float)
    acc = None
    for rec in records:
        img = recon.fan_image([rec], ranges, bearings, interp="linear", window=window, backend=backend)
        r, p = _profile(np.abs(img.image) ** 2, ranges, bins)
        acc = p if acc is None else acc + p
    return FlsObservation(r, acc / len(records), bearings, levels, len(records))


def observe_frames(intensity, ranges, bearings_rad, *, levels: str = "relative", bins: int = 120) -> FlsObservation:
    """A log already beamformed by another system: intensity [frame, range, bearing] (power,
    not dB). Its processing gain is unknown, so treat it as relative unless it was made by
    this suite's own imaging."""
    intensity = np.asarray(intensity, dtype=float)
    if intensity.ndim == 2:
        intensity = intensity[None]
    ranges = np.asarray(ranges, dtype=float)
    profiles = [_profile(frame, ranges, bins) for frame in intensity]
    return FlsObservation(profiles[0][0], np.mean([p for _, p in profiles], axis=0), np.asarray(bearings_rad, dtype=float),
                          levels, len(intensity), frames=intensity)


@dataclass
class VendorFlsFrames:
    """Decoded polar FLS frames from a vendor binary log (Oculus `.oculus` or SoundMetrics `.aris`)."""
    frames: np.ndarray                         # [n_frames, n_ranges, n_beams] linear power
    ranges_m: np.ndarray                       # [n_ranges] bin centres, m
    r_edges_m: np.ndarray                      # [n_ranges + 1] bin edges, m
    bearings_deg: np.ndarray                   # [n_beams] deg
    bearings_rad: np.ndarray                   # [n_beams] rad
    frequency_hz: float
    sound_speed_m_s: float
    range_resolution_m: float
    vendor: str
    metadata: dict = field(default_factory=dict)

    @property
    def intensity(self) -> np.ndarray:
        return self.frames


def read_oculus_frames(path, max_frames: int | None = None) -> VendorFlsFrames:
    """Our binary parser for Blueprint Subsea Oculus `.oculus` logs (pure `struct` + `numpy`).

    Synchronises on little-endian `oculusId == 0x4f53` across raw UDP captures or ViewPoint
    `.oculus` file wrappers and decodes `messageSimplePingResult` (`msgId & 0xff == 0x23`)
    v1 (122-byte header) and v2 (202-byte header) polar `[n_ranges, n_beams]` payloads
    (`uint8`, `uint16`, 24-bit, or `uint32`, with optional 4-byte per-range gain prefix when
    `flags & 0x04` is set). Converts vendor amplitude (and optional gamma curve) to linear
    power `[frame, range, bearing]` plus `r_edges_m`.

    Source of the layout: Blueprint Subsea Oculus public network protocol as described for UW-APL
    `liboculus` (`BSD-3`; `via secondary`). Whether liboculus's own header was opened is not recorded
    (provenance not recorded); no liboculus code is copied or linked.
    """
    data = Path(path).read_bytes()
    n_bytes = len(data)
    sync_bytes = b"\x53\x4f"                   # little-endian 0x4f53

    frames_list: list[np.ndarray] = []
    ping_ids: list[int] = []
    ref_n_ranges = None
    ref_n_beams = None
    ref_range_res = None
    ref_bearings_deg = None
    ref_freq = 0.0
    ref_sos = NOMINAL_SOUND_SPEED
    ref_version = 1
    ref_bpp = 1
    ref_gamma = 0
    resampled = 0

    pos = 0
    while pos <= n_bytes - 16:
        idx = data.find(sync_bytes, pos)
        if idx < 0 or idx > n_bytes - 16:
            break
        oculus_id, _src, _dst, msg_id, msg_ver, payload_size, _spare2 = struct.unpack_from("<HHHHHIH", data, idx)
        if oculus_id != 0x4F53:
            pos = idx + 1
            continue
        low_msg = msg_id & 0x00FF
        if low_msg != 0x23:
            # Non-ping Oculus message: skip if payload_size looks plausible, else step 2 bytes.
            if 0 < payload_size <= n_bytes - idx - 16 and low_msg in (0x01, 0x15, 0x22, 0x80):
                pos = idx + 16 + payload_size
            else:
                pos = idx + 2
            continue

        ver = 2 if msg_ver == 2 else 1
        min_hdr = 202 if ver == 2 else 122
        if idx + min_hdr > n_bytes:
            pos = idx + 2
            continue

        gamma_u8 = data[idx + 19]
        flags_u8 = data[idx + 20]
        fire_sos = struct.unpack_from("<d", data, idx + 37)[0]
        if ver == 1:
            ping_id, _status, freq, _temp, _press, sos_used, _t_start = struct.unpack_from("<IIddddI", data, idx + 53)
            data_size_code = data[idx + 97]
            range_res, n_ranges, n_beams, img_offset, img_size, msg_size = struct.unpack_from("<dHHIII", data, idx + 98)
            bearing_off = 122
        else:
            ping_id, _status, freq, _temp, _press, _hdg, _pitch, _roll, sos_used, _t_start = struct.unpack_from(
                "<IIdddddddd", data, idx + 89
            )
            data_size_code = data[idx + 161]
            range_res, n_ranges, n_beams = struct.unpack_from("<dHH", data, idx + 162)
            img_offset, img_size, msg_size = struct.unpack_from("<III", data, idx + 190)
            bearing_off = 202

        bpp_map = {0: 1, 1: 2, 2: 3, 3: 4}
        bpp = bpp_map.get(data_size_code)
        if (
            bpp is None
            or n_ranges == 0
            or n_beams == 0
            or not (0.0 < range_res < 100.0)
            or not np.isfinite(freq)
            or freq <= 0.0
            or img_offset < bearing_off + 2 * n_beams
            or idx + img_offset > n_bytes
        ):
            pos = idx + 2
            continue

        expected_plain = n_ranges * n_beams * bpp
        expected_gain = n_ranges * (4 + n_beams * bpp)
        has_row_gain = bool(flags_u8 & 0x04) and img_size == expected_gain
        actual_img_bytes = expected_gain if has_row_gain else expected_plain
        if idx + img_offset + actual_img_bytes > n_bytes:
            pos = idx + 2
            continue

        bearings_i16 = np.frombuffer(data, dtype="<i2", count=n_beams, offset=idx + bearing_off)
        bearings_deg = bearings_i16.astype(np.float64) * 0.01

        raw_buf = memoryview(data)[idx + img_offset : idx + img_offset + actual_img_bytes]
        row_gains = None
        if has_row_gain:
            row_stride = 4 + n_beams * bpp
            rows_u8 = np.frombuffer(raw_buf, dtype=np.uint8).reshape(n_ranges, row_stride)
            row_gains = np.frombuffer(np.ascontiguousarray(rows_u8[:, :4]), dtype="<u4").astype(np.float64)
            pix_bytes = np.ascontiguousarray(rows_u8[:, 4:]).tobytes()
        else:
            pix_bytes = raw_buf

        if bpp == 1:
            amp = np.frombuffer(pix_bytes, dtype=np.uint8).reshape(n_ranges, n_beams).astype(np.float64) / 255.0
        elif bpp == 2:
            amp = np.frombuffer(pix_bytes, dtype="<u2").reshape(n_ranges, n_beams).astype(np.float64) / 65535.0
        elif bpp == 4:
            amp = np.frombuffer(pix_bytes, dtype="<u4").reshape(n_ranges, n_beams).astype(np.float64) / 4294967295.0
        else:
            u8 = np.frombuffer(pix_bytes, dtype=np.uint8).reshape(n_ranges, n_beams, 3).astype(np.uint32)
            amp = (u8[:, :, 0] | (u8[:, :, 1] << 8) | (u8[:, :, 2] << 16)).astype(np.float64) / 16777215.0

        # Invert optional hardware gamma compression (`0` or `255` means linear gamma = 1.0).
        if gamma_u8 not in (0, 255):
            gamma_val = max(gamma_u8 / 255.0, 0.05)
            amp = np.power(np.clip(amp, 0.0, 1.0), 1.0 / gamma_val)

        power = amp * amp
        if row_gains is not None:
            # `sendGain` prefixes each range row with linear gain applied to that row; undo it.
            valid_g = np.where(row_gains > 0.0, row_gains, 1.0)
            power = power / (valid_g[:, None] / np.median(valid_g))

        sos_eff = float(sos_used) if 1300.0 <= sos_used <= 1700.0 else (
            float(fire_sos) if 1300.0 <= fire_sos <= 1700.0 else NOMINAL_SOUND_SPEED
        )

        if ref_n_ranges is None:
            ref_n_ranges = int(n_ranges)
            ref_n_beams = int(n_beams)
            ref_range_res = float(range_res)
            ref_bearings_deg = bearings_deg
            ref_freq = float(freq)
            ref_sos = sos_eff
            ref_version = ver
            ref_bpp = bpp * 8
            ref_gamma = int(gamma_u8)
        elif (n_ranges != ref_n_ranges) or (n_beams != ref_n_beams) or abs(range_res - ref_range_res) > 1e-6:
            # Resample onto first ping's polar grid if range/beam count changed mid-file.
            r_cur = (np.arange(n_ranges, dtype=np.float64) + 0.5) * range_res
            r_ref = (np.arange(ref_n_ranges, dtype=np.float64) + 0.5) * ref_range_res
            tmp = np.empty((ref_n_ranges, n_beams), dtype=np.float64)
            for b_i in range(n_beams):
                tmp[:, b_i] = np.interp(r_ref, r_cur, power[:, b_i], left=power[0, b_i], right=power[-1, b_i])
            if n_beams != ref_n_beams:
                power_rs = np.empty((ref_n_ranges, ref_n_beams), dtype=np.float64)
                for r_i in range(ref_n_ranges):
                    power_rs[r_i, :] = np.interp(ref_bearings_deg, bearings_deg, tmp[r_i, :])
                power = power_rs
            else:
                power = tmp
            resampled += 1

        frames_list.append(power)
        ping_ids.append(int(ping_id))
        pkt_advance = max(int(msg_size), 16 + int(payload_size), int(img_offset) + actual_img_bytes)
        pos = idx + max(pkt_advance, min_hdr)
        if max_frames is not None and len(frames_list) >= int(max_frames):
            break

    if not frames_list:
        raise ValueError(f"{path}: no valid Oculus SimplePingResult (0x4f53 / msgId 0x23) frames found")

    r_edges = np.arange(ref_n_ranges + 1, dtype=np.float64) * ref_range_res
    r_centres = 0.5 * (r_edges[:-1] + r_edges[1:])
    return VendorFlsFrames(
        frames=np.stack(frames_list, axis=0),
        ranges_m=r_centres,
        r_edges_m=r_edges,
        bearings_deg=ref_bearings_deg,
        bearings_rad=np.radians(ref_bearings_deg),
        frequency_hz=ref_freq,
        sound_speed_m_s=ref_sos,
        range_resolution_m=ref_range_res,
        vendor="oculus",
        metadata={
            "msg_version": ref_version,
            "sample_bits": ref_bpp,
            "gamma_u8": ref_gamma,
            "ping_ids": ping_ids,
            "resampled_frames": resampled,
        },
    )


def read_aris_frames(
    path,
    max_frames: int | None = None,
    *,
    display_db_span: float = 80.0,
    fov_deg: float = 28.0,
) -> VendorFlsFrames:
    """Our binary parser for SoundMetrics ARIS `.aris` logs (pure `struct` + `numpy`).

    Parses the 1024-byte `DFH` file header (`magic == 0x00534c46` = `"FLS\\0"`), followed by
    1024-byte per-frame headers and `[n_samples, n_beams]` `uint8` dB-mapped polar samples
    (beam counts 48/64/96/128 or arbitrary positive count), reading sample start/window range
    and inverting the 8-bit dB mapping back to linear power `[frame, range, bearing]`.

    Source: SoundMetrics public ARIS file format SDK specification (`ArisFileHeader` /
    `ArisFrameHeader`; `via secondary`). No SoundMetrics SDK code is copied or linked.
    """
    if display_db_span <= 0.0:
        raise ValueError("display_db_span must be positive")
    data = Path(path).read_bytes()
    if len(data) < 1024:
        raise ValueError(f"{path}: file shorter than 1024-byte ARIS DFH header ({len(data)} bytes)")

    (
        magic,
        frame_count_hdr,
        _frame_rate,
        high_res,
        num_beams,
        sample_rate,
        samples_per_ch,
        rx_gain_db,
        win_start_hdr,
        win_len_hdr,
        reverse_flag,
        serial_num,
    ) = struct.unpack_from("<IIIIIfIIffII", data, 0)

    if magic != 0x00534C46:
        raise ValueError(f"{path}: expected ARIS DFH magic 0x00534c46 ('FLS\\0'), got 0x{magic:08x}")
    if num_beams == 0 or samples_per_ch == 0:
        raise ValueError(f"{path}: invalid ARIS dimensions (beams={num_beams}, samples={samples_per_ch})")

    frame_payload_bytes = int(samples_per_ch) * int(num_beams)
    stride = 1024 + frame_payload_bytes
    avail_frames = (len(data) - 1024) // stride
    n_to_read = avail_frames if frame_count_hdr == 0 else min(int(frame_count_hdr), avail_frames)
    if max_frames is not None:
        n_to_read = min(n_to_read, int(max_frames))
    if n_to_read <= 0:
        raise ValueError(f"{path}: ARIS header valid but no complete frames present")

    frames_list: list[np.ndarray] = []
    frame_indices: list[int] = []
    ref_win_start = None
    ref_win_len = None
    ref_sos = NOMINAL_SOUND_SPEED
    ref_freq = 3.0e6 if high_res else 1.8e6
    freq_confirmed = False
    resampled = 0

    for k in range(n_to_read):
        f_off = 1024 + k * stride
        f_idx = struct.unpack_from("<I", data, f_off)[0]
        f_magic = struct.unpack_from("<I", data, f_off + 12)[0]
        if f_magic not in (0, 0x00534C46):
            raise ValueError(f"{path}: corrupt ARIS frame {k} magic 0x{f_magic:08x}")
        f_win_start, f_win_len = struct.unpack_from("<ff", data, f_off + 52)
        f_sos = struct.unpack_from("<f", data, f_off + 208)[0]
        f_freq_khz_or_hz = struct.unpack_from("<f", data, f_off + 288)[0]

        w_start = float(f_win_start) if (np.isfinite(f_win_start) and f_win_start > 0.0) else float(win_start_hdr)
        w_len = float(f_win_len) if (np.isfinite(f_win_len) and f_win_len > 0.0) else float(win_len_hdr)
        if not (w_len > 0.0):
            raise ValueError(f"{path}: ARIS frame {k} has non-positive window length {w_len}")

        if np.isfinite(f_sos) and 1300.0 <= f_sos <= 1700.0 and k == 0:
            ref_sos = float(f_sos)
        if np.isfinite(f_freq_khz_or_hz) and k == 0:
            if 100.0e3 <= f_freq_khz_or_hz <= 5.0e6:
                ref_freq = float(f_freq_khz_or_hz)
                freq_confirmed = True
            elif 100.0 <= f_freq_khz_or_hz <= 5000.0:
                ref_freq = float(f_freq_khz_or_hz) * 1.0e3
                freq_confirmed = True

        raw_u8 = np.frombuffer(data, dtype=np.uint8, count=frame_payload_bytes, offset=f_off + 1024).reshape(
            int(samples_per_ch), int(num_beams)
        )
        if reverse_flag:
            raw_u8 = raw_u8[:, ::-1]

        # Convert 8-bit linear-in-dB display values back to linear power in (0, 1].
        db_rel = (raw_u8.astype(np.float64) / 255.0 - 1.0) * float(display_db_span)
        power = np.power(10.0, db_rel / 10.0)

        if ref_win_start is None:
            ref_win_start = w_start
            ref_win_len = w_len
        elif abs(w_start - ref_win_start) > 1e-5 or abs(w_len - ref_win_len) > 1e-5:
            r_cur = np.linspace(w_start + 0.5 * w_len / samples_per_ch, w_start + w_len - 0.5 * w_len / samples_per_ch, samples_per_ch)
            r_ref = np.linspace(
                ref_win_start + 0.5 * ref_win_len / samples_per_ch,
                ref_win_start + ref_win_len - 0.5 * ref_win_len / samples_per_ch,
                samples_per_ch,
            )
            tmp = np.empty_like(power)
            for b_i in range(int(num_beams)):
                tmp[:, b_i] = np.interp(r_ref, r_cur, power[:, b_i], left=power[0, b_i], right=power[-1, b_i])
            power = tmp
            resampled += 1

        frames_list.append(power)
        frame_indices.append(int(f_idx))

    r_edges = np.linspace(ref_win_start, ref_win_start + ref_win_len, int(samples_per_ch) + 1, dtype=np.float64)
    r_centres = 0.5 * (r_edges[:-1] + r_edges[1:])
    range_res = float(ref_win_len) / int(samples_per_ch)
    # SoundMetrics ARIS beams span [-fov_deg/2, +fov_deg/2] across beam centres.
    if int(num_beams) > 1:
        bearings_deg = np.linspace(-0.5 * float(fov_deg), 0.5 * float(fov_deg), int(num_beams), dtype=np.float64)
    else:
        bearings_deg = np.array([0.0], dtype=np.float64)

    return VendorFlsFrames(
        frames=np.stack(frames_list, axis=0),
        ranges_m=r_centres,
        r_edges_m=r_edges,
        bearings_deg=bearings_deg,
        bearings_rad=np.radians(bearings_deg),
        frequency_hz=ref_freq,
        sound_speed_m_s=ref_sos,
        range_resolution_m=range_res,
        vendor="aris",
        metadata={
            "num_beams": int(num_beams),
            "samples_per_channel": int(samples_per_ch),
            "sample_rate_hz": float(sample_rate),
            "receiver_gain_db": int(rx_gain_db),
            "high_resolution": bool(high_res),
            "serial_number": int(serial_num),
            "display_db_span": float(display_db_span),
            "frequency_confirmed": freq_confirmed,
            "frame_indices": frame_indices,
            "resampled_frames": resampled,
        },
    )


def observe_tvg_corrected_frames(
    frames,
    r_edges_m,
    *,
    bearings_rad=None,
    input_scale: str = "linear",
    display_db_span: float | None = None,
    undo_tvg_spreading: float = 0.0,
    undo_tvg_alpha_db_per_m: float = 0.0,
    levels: str = "relative",
    bins: int = 120,
) -> FlsObservation:
    """Invert display dB mapping and firmware TVG (`X log10(r) + 2 alpha r`) on beamformed FLS frames.

    `frames`: `[frame, range, bearing]` or `[range, bearing]`.
    `r_edges_m`: `[n_ranges + 1]` bin edges in metres (or `[n_ranges]` bin centres).
    `input_scale`: `"linear"` (power), `"amplitude"`, `"db"`, `"uint8_db"`, or `"uint16_db"`.
    When firmware baked receiver TVG `X log10(r) + 2 * alpha * r` (dB) into exported frames,
    `undo_tvg_spreading=X` and `undo_tvg_alpha_db_per_m=alpha` remove it before fitting
    physical `gpusonar` reverberation strengths.
    """
    arr = np.asarray(frames, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"frames must have shape [frame, range, bearing] or [range, bearing], got {arr.shape}")
    _, n_ranges, n_beams = arr.shape

    r_arr = np.asarray(r_edges_m, dtype=np.float64)
    if len(r_arr) == n_ranges + 1:
        ranges = 0.5 * (r_arr[:-1] + r_arr[1:])
    elif len(r_arr) == n_ranges:
        ranges = r_arr
    else:
        raise ValueError(f"r_edges_m length {len(r_arr)} must be n_ranges + 1 ({n_ranges + 1}) or n_ranges ({n_ranges})")

    scale = str(input_scale).lower()
    if scale in ("linear", "power"):
        power = np.maximum(arr, 0.0)
    elif scale == "amplitude":
        power = np.abs(arr) ** 2
    elif scale == "db":
        power = np.power(10.0, arr / 10.0)
    elif scale in ("uint8_db", "uint16_db"):
        if display_db_span is None or float(display_db_span) <= 0.0:
            raise ValueError(f"input_scale={input_scale!r} requires a positive display_db_span (e.g. 40.0)")
        g_max = 255.0 if scale == "uint8_db" else 65535.0
        db_val = (arr / g_max - 1.0) * float(display_db_span)
        power = np.power(10.0, db_val / 10.0)
    else:
        raise ValueError(f"unknown input_scale {input_scale!r}; expected linear, amplitude, db, uint8_db, or uint16_db")

    if undo_tvg_spreading != 0.0 or undo_tvg_alpha_db_per_m != 0.0:
        r_safe = np.maximum(ranges, 1.0e-3)
        tvg_db = float(undo_tvg_spreading) * np.log10(r_safe) + 2.0 * float(undo_tvg_alpha_db_per_m) * r_safe
        power = power * np.power(10.0, -tvg_db / 10.0)[None, :, None]

    if bearings_rad is None:
        bearings = np.linspace(-np.radians(40.0), np.radians(40.0), n_beams, dtype=np.float64)
    else:
        bearings = np.asarray(bearings_rad, dtype=np.float64)

    return observe_frames(power, ranges, bearings, levels=levels, bins=bins)


def _scenario_sonar_and_depths(scenario_cfg: dict) -> tuple:
    """Return `(sonar_model_or_none, z_sonar_m, z_bottom_m_or_none, z_surface_m_or_none, sound_speed_m_s)`."""
    from . import environment as site
    from .sonar import SonarModel

    cfg = copy.deepcopy(scenario_cfg)
    env = cfg.get("environment") or {}
    if isinstance(env, str) or (isinstance(env, dict) and not env.get("_resolved")):
        try:
            env = site.resolve(env, strict=False)
        except Exception:
            env = env if isinstance(env, dict) else {}
    c = float(env.get("sound_speed", env.get("sound_speed_m_s", NOMINAL_SOUND_SPEED)))

    plat = cfg.get("platform") or {}
    if plat.get("legs"):
        z_sonar = float(plat["legs"][0].get("start", [0.0, 0.0, 0.0])[2])
    else:
        z_sonar = float(plat.get("position", [0.0, 0.0, 0.0])[2])

    sonar = None
    if cfg.get("sonar") is not None:
        try:
            sonar = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))
        except Exception:
            sonar = None

    z_bottom = None
    z_surface = None
    for item in cfg.get("reverberation") or []:
        if not isinstance(item, dict):
            continue
        model = item.get("model", "lambert")
        bz = item.get("boundary_z")
        if bz is not None:
            bz_f = float(bz)
            if abs(bz_f) <= 1.0e-6 or model in site.SURFACE_REVERB_MODELS:
                z_surface = bz_f
            elif bz_f > z_sonar:
                z_bottom = bz_f
    prop = cfg.get("propagation") or {}
    if z_bottom is None:
        for cand in (prop.get("bottom_z"), env.get("site_water_depth"), env.get("water_depth"), env.get("water_depth_m")):
            if cand is not None and float(cand) > z_sonar:
                z_bottom = float(cand)
                break
    if z_surface is None and ("surface_z" in prop or any(
        isinstance(it, dict) and it.get("model") in site.SURFACE_REVERB_MODELS for it in (cfg.get("reverberation") or [])
    )):
        z_surface = float(prop.get("surface_z", 0.0))

    return sonar, z_sonar, z_bottom, z_surface, c


def check_fls_bottom_onset(
    ranges,
    observed_profile_db,
    scenario_cfg,
    *,
    max_grazing_deg: float | None = None,
    onset_rise_db: float = 6.0,
    rel_tol: float = 0.30,
    abs_tol_m: float = 4.0,
) -> dict:
    """Check whether the sharp rising edge of the first bottom return matches scenario altitude/tilt.

    Compares the observed rising-edge range `r_onset` against `h_alt / sin(theta_max_grazing)`
    (with main-lobe null skirt allowance when `max_grazing_deg` is inferred from an unbaffled
    `sinc` vertical pattern), emitting `geometry_warning` when they disagree significantly
    (`docs/tasks/REAL_DATA.md:14`).
    """
    cfg = load_scenario_config(scenario_cfg) if isinstance(scenario_cfg, str) else copy.deepcopy(scenario_cfg)
    r = np.asarray(ranges, dtype=np.float64)
    prof_db = np.asarray(observed_profile_db, dtype=np.float64)
    sonar, z_sonar, z_bottom, _z_surf, _c = _scenario_sonar_and_depths(cfg)

    if z_bottom is None or z_bottom <= z_sonar or len(r) < 5:
        return {
            "estimated_bottom_onset_m": None,
            "expected_bottom_onset_m": None,
            "altitude_m": None if z_bottom is None else float(z_bottom - z_sonar),
            "max_grazing_deg": None,
            "geometry_warning": None,
        }

    h_alt = float(z_bottom - z_sonar)
    rpy = (cfg.get("platform") or {}).get("rpy", [0.0, 0.0, 0.0])

    explicit_grazing = max_grazing_deg is not None
    if explicit_grazing:
        theta_3db = np.radians(np.clip(float(max_grazing_deg), 0.5, 90.0))
        theta_null = theta_3db
    elif sonar is not None:
        b_world = np.asarray(core.rotation_ned(*rpy), dtype=np.float64) @ np.asarray(sonar.boresight, dtype=np.float64)
        b_world /= max(np.linalg.norm(b_world), 1.0e-12)
        dep_rad = float(np.arcsin(np.clip(b_world[2], -1.0, 1.0)))
        bw_el = float(sonar.beamwidth_el)
        if np.isfinite(bw_el) and bw_el > 0.0:
            theta_3db = float(np.clip(dep_rad + 0.5 * bw_el, np.radians(1.0), 0.5 * np.pi))
            theta_null = float(np.clip(dep_rad + bw_el / 0.886, np.radians(1.0), 0.5 * np.pi))
        else:
            theta_3db = theta_null = 0.5 * np.pi
    else:
        theta_3db = theta_null = 0.5 * np.pi

    expected_onset = float(h_alt / np.sin(theta_3db))
    r_null = float(h_alt / np.sin(theta_null))

    # Median-smooth across a few bins so isolated point-target spikes do not masquerade as bottom onset.
    k_med = max(1, min(5, (len(prof_db) // 12) | 1))
    smooth_db = median_filter(prof_db, size=k_med, mode="nearest") if k_med > 1 else prof_db.copy()

    i_peak = int(np.argmax(smooth_db))
    peak_db = float(smooth_db[i_peak])
    estimated_onset = None

    if i_peak >= 2:
        pre = smooth_db[:i_peak]
        i_min = int(np.argmin(pre))
        floor_db = float(pre[i_min])
        rise = peak_db - floor_db
        if rise >= float(onset_rise_db):
            # Half-power (-3 dB) point on the rising wall is invariant to how deep the pre-onset noise floor lies.
            target_db = max(floor_db + 3.0, peak_db - 3.0103)
            seg_r = r[i_min : i_peak + 1]
            seg_y = smooth_db[i_min : i_peak + 1]
            crossings = np.flatnonzero(seg_y >= target_db)
            if len(crossings) > 0:
                c_idx = int(crossings[0])
                if c_idx == 0:
                    estimated_onset = float(seg_r[0])
                else:
                    y0, y1 = float(seg_y[c_idx - 1]), float(seg_y[c_idx])
                    frac = (target_db - y0) / max(y1 - y0, 1.0e-9)
                    estimated_onset = float(seg_r[c_idx - 1] + np.clip(frac, 0.0, 1.0) * (seg_r[c_idx] - seg_r[c_idx - 1]))
    elif smooth_db[0] - float(np.median(smooth_db[-max(3, len(smooth_db) // 8) :])) >= max(10.0, float(onset_rise_db)):
        # Profile is already on its post-onset decay right at ranges[0].
        if r[0] < 0.70 * min(r_null, expected_onset) - float(abs_tol_m):
            estimated_onset = float(r[0])

    if explicit_grazing:
        lo_ok = min(expected_onset * (1.0 - float(rel_tol)), expected_onset - float(abs_tol_m))
        hi_ok = max(expected_onset * (1.0 + float(rel_tol)), expected_onset + float(abs_tol_m))
    else:
        lo_ok = min(r_null * (1.0 - float(rel_tol)), r_null - float(abs_tol_m))
        hi_ok = max(expected_onset * (1.0 + float(rel_tol)), expected_onset + float(abs_tol_m))

    warning = None
    if estimated_onset is not None and not (lo_ok <= estimated_onset <= hi_ok):
        implied_alt = estimated_onset * np.sin(0.5 * (theta_3db + theta_null))
        warning = (
            f"First bottom return rising edge at {estimated_onset:.1f} m disagrees with scenario "
            f"expected onset {expected_onset:.1f} m (altitude {h_alt:.1f} m, max grazing "
            f"{np.degrees(theta_3db):.1f} deg; implies altitude ~ {implied_alt:.1f} m). "
            f"Check water_depth_m, platform depth, and vertical tilt before trusting fitted offset_db."
        )
    elif estimated_onset is None and (r[0] < 0.5 * r_null) and (r[-1] > 1.5 * expected_onset):
        # Window easily spans expected onset, yet no rise of >= onset_rise_db occurred anywhere.
        dyn = float(np.percentile(smooth_db, 95) - np.percentile(smooth_db, 10))
        if dyn < 3.0:
            warning = (
                f"No bottom-return onset step (>={onset_rise_db:.1f} dB) observed across {r[0]:.1f}..{r[-1]:.1f} m "
                f"despite scenario expecting seafloor onset near {expected_onset:.1f} m (altitude {h_alt:.1f} m)."
            )

    return {
        "estimated_bottom_onset_m": estimated_onset,
        "expected_bottom_onset_m": expected_onset,
        "altitude_m": h_alt,
        "max_grazing_deg": float(np.degrees(theta_3db)),
        "geometry_warning": warning,
    }


@dataclass
class FlsCalibration:
    boundaries: list                           # per boundary: {boundary_z, model, offset_db, share, constrained}
    noise_offset_db: float | None
    noise_constrained: bool
    reference_noise_level_db: float            # the spectrum level the noise term was simulated at
    levels: str
    anchor: str | None                         # what was held fixed for a relative log
    fit_rms_db: float                          # RMS misfit of the fitted profile, dB
    ranges: np.ndarray = field(repr=False, default=None)
    observed_db: np.ndarray = field(repr=False, default=None)
    fitted_db: np.ndarray = field(repr=False, default=None)
    parts_db: dict = field(repr=False, default=None)
    estimated_bottom_onset_m: float | None = None
    expected_bottom_onset_m: float | None = None
    geometry_warning: str | None = None
    bases: dict | None = field(repr=False, default=None)   # unscaled basis profiles, for calibrate_fls(bases=...)

    @property
    def rms_residual_db(self) -> float:
        return self.fit_rms_db

    @property
    def scenario_overrides(self) -> dict:
        return self.overrides()

    def overrides(self) -> dict:
        """Scenario overrides that apply the calibration: `load_scenario_config(name, cal.overrides())`.
        Terms the log did not constrain are left as the scenario has them."""
        out = {"reverberation": [{k: v for k, v in b["item"].items()} for b in self.boundaries]}
        for o, b in zip(out["reverberation"], self.boundaries):
            if b["constrained"]:
                o["offset_db"] = float(b["item"].get("offset_db", 0.0) + b["offset_db"])
                if b.get("k_shape") is not None:          # a K-corrected offset holds only with its texture
                    o["k_shape"] = float(b["k_shape"])
        if self.noise_constrained and self.noise_offset_db is not None:
            out["receiver"] = {"ambient_noise": {"level_db": float(self.reference_noise_level_db + self.noise_offset_db)}}
        return _to_builtin(out)

    def report(self) -> str:
        lines = []
        if self.geometry_warning:
            lines.append(f"WARNING (geometry): {self.geometry_warning}")
        lines.extend([
            f"levels: {self.levels}" + (f" (held fixed: {self.anchor})" if self.anchor else ""),
            f"fit: {self.fit_rms_db:.2f} dB RMS over {len(self.ranges)} range bins from {self.ranges[0]:.0f} to {self.ranges[-1]:.0f} m",
        ])
        if self.estimated_bottom_onset_m is not None and self.expected_bottom_onset_m is not None:
            lines.append(
                f"bottom onset: observed {self.estimated_bottom_onset_m:.1f} m vs scenario {self.expected_bottom_onset_m:.1f} m"
            )
        for b in self.boundaries:
            what = f"boundary at z = {b['boundary_z']:g} m ({b['model']})"
            if b["constrained"]:
                lines.append(f"{what}: move by {b['offset_db']:+.1f} dB (up to {100 * b['share']:.0f}% of the profile)"
                             + (f"; K shape {b['k_shape']:.2f}: median correction {b['k_median_correction_db']:+.2f} dB"
                                if b.get("k_shape") is not None else ""))
            else:
                lines.append(f"{what}: not constrained by this log (at most {100 * b['share']:.0f}% of the profile)")
        if self.noise_constrained:
            lines.append(f"ambient noise: {self.reference_noise_level_db + self.noise_offset_db:.1f} dB re 1 uPa^2/Hz at the centre frequency"
                         + ("" if self.levels == "absolute" else " (relative to the held term)"))
        else:
            lines.append("ambient noise: not constrained by this log")
        return "\n".join(lines)


FlsCalibrationResult = FlsCalibration


def _simulate_part(cfg: dict, ranges, bearings, bins, pings, backend, *, reverberation, noise_level_db):
    from .sim import run_scenario
    c = copy.deepcopy(cfg)
    c["scene"] = []
    c["reverberation"] = reverberation
    c["pings"] = dict(c.get("pings", {}), count=pings)
    rx = dict(c.get("receiver") or {})
    rx.pop("ambient_noise", None)
    rx["noise_rms"] = 0.0
    rx["adc"] = False
    if noise_level_db is not None:
        rx["ambient_noise"] = {"level_db": noise_level_db}
    c["receiver"] = rx
    records = run_scenario(c, backend=backend).records
    return observe_records(records, ranges, bearings, bins=bins, backend=backend).profile


def calibrate_fls(observation: FlsObservation, scenario, *, anchor: str = "noise", reference_noise_level_db: float = 50.0,
                  pings: int = 3, backend=core.Backend.Host, k_shapes=None, bases: dict | None = None) -> FlsCalibration:
    """Fit the scenario's boundaries and noise to an observed range profile.

    `scenario` names the sonar, the geometry (depth, attitude, water depth) and the
    boundaries of the log's setting: its `reverberation` list says which boundaries exist
    and with which model; its strengths are the starting point the offsets are relative to.
    `anchor` matters for a relative log only: "noise" keeps the scenario's noise and moves
    the boundaries, or "boundary:0" keeps the first boundary and moves the rest.

    `k_shapes` (opt-in; sonar-s9mc): the K shape nu of a boundary's texture, as {index: nu} or a list by index (None:
    Rayleigh), e.g. from `k_clutter_fit.fit_k_clutter_texture` on the same log. The profile is a median over
    bearings, and the median of K intensity is `k_clutter_fit.k_median_ratio(nu)` times that of Rayleigh intensity
    of the same mean (0.783, -1.06 dB at nu 2.5; the median is ours, from the K CDF of Lyons and Abraham 1999
    Table I, confirmed), so against a Rayleigh basis a K seabed reads low by that much. A boundary given a shape has its Rayleigh basis scaled by the ratio, which moves only its offset (by
    -10 log10 of the ratio; NNLS scales the coefficient inversely, the fitted profile is unchanged) and sets
    `k_shape` in its overrides so the offset is used with the texture it was fitted for. The scaling is exact where
    that boundary dominates the profile and approximate where it mixes with other terms. A boundary whose scenario
    item already has a `k_shape` is simulated with its texture and is not scaled again. Unset (the default) or all
    None: the result is bit-for-bit the uncorrected one.
    `bases`: the unscaled basis profiles of an earlier call on the same observation and scenario
    (`FlsCalibration.bases`), to refit without simulating again.
    """
    cfg = load_scenario_config(scenario) if isinstance(scenario, str) else copy.deepcopy(scenario)
    bins = len(observation.ranges)
    # The same fine range grid the observation was imaged on is not known for foreign frames;
    # a grid with eight samples per bin over the same span reduces to the same bins.
    step = (observation.ranges[-1] - observation.ranges[0]) / max(bins - 1, 1) / 8.0
    if step <= 0.0:
        step = 0.05
    ranges_fine = np.maximum(observation.ranges[0] - 3.5 * step + step * np.arange(bins * 8), 0.05)
    items = list(cfg.get("reverberation") or [])
    if bases is None:
        parts = {}
        for i, item in enumerate(items):
            parts[f"boundary:{i}"] = _simulate_part(cfg, ranges_fine, observation.bearings, bins, pings, backend,
                                                    reverberation=[item], noise_level_db=None)
        parts["noise"] = _simulate_part(cfg, ranges_fine, observation.bearings, bins, pings, backend,
                                        reverberation=[], noise_level_db=reference_noise_level_db)
    else:
        want = [f"boundary:{i}" for i in range(len(items))] + ["noise"]
        if list(bases) != want or any(np.shape(bases[n]) != (bins,) for n in want):
            raise ValueError(f"bases must hold {want}, each of {bins} range bins, from the same observation and scenario")
        parts = {n: np.asarray(bases[n], dtype=float) for n in want}
    raw_bases = dict(parts)
    k_ratio = {}
    if k_shapes is not None:
        shapes = dict(k_shapes) if isinstance(k_shapes, dict) else dict(enumerate(k_shapes))
        for i, nu in shapes.items():
            i = int(i)
            if not 0 <= i < len(items):
                raise ValueError(f"k_shapes names boundary {i}; the scenario has {len(items)}")
            if nu is None or items[i].get("k_shape") is not None:
                continue
            from .k_clutter_fit import k_median_ratio
            k_ratio[i] = (float(nu), k_median_ratio(float(nu)))
            parts = dict(parts)
            parts[f"boundary:{i}"] = parts[f"boundary:{i}"] * k_ratio[i][1]
    names = list(parts)
    obs = np.asarray(observation.profile, dtype=float)
    ok = obs > 0
    A = np.stack([parts[n][ok] / obs[ok] for n in names], axis=1)      # relative error: every range counts the same
    coef, _ = nnls(A, np.ones(ok.sum()))
    fitted = sum(c * parts[n] for c, n in zip(coef, names))
    share = {n: float(np.max(c * parts[n][ok] / np.maximum(fitted[ok], 1e-300))) for c, n in zip(coef, names)}
    constrained = {n: share[n] >= 0.1 for n in names}
    gains_db = {n: (10 * np.log10(c) if c > 0 else -np.inf) for c, n in zip(coef, names)}
    held = None
    if observation.levels != "absolute":
        # An unknown gain multiplies the log: only differences between the terms are known.
        held = anchor if constrained.get(anchor, False) else next((n for n in names if constrained[n]), None)
        if held is None:
            raise ValueError("no term of the model reaches a tenth of the observed profile")
        # The held term keeps the scenario's value; for noise that is the scenario's own level.
        hold_at = 0.0
        if held == "noise":
            from .sim.simulator import _noise_spectrum
            spec = _noise_spectrum((cfg.get("receiver") or {}).get("ambient_noise"))
            if spec is None:
                raise ValueError("anchor 'noise' needs receiver.ambient_noise in the scenario")
            from .sonar import SonarModel
            w = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides")).config["transmit"]["waveform"]
            fc = 0.5 * (float(w["f_start"]) + float(w.get("f_stop", w["f_start"])))
            hold_at = float(spec(np.array([fc]))[0]) - reference_noise_level_db
        shift = hold_at - gains_db[held]
        gains_db = {n: g + shift for n, g in gains_db.items()}
    rms = float(np.sqrt(np.mean((10 * np.log10(np.maximum(fitted[ok], 1e-300) / obs[ok])) ** 2)))
    boundaries = [{"boundary_z": float(item["boundary_z"]), "model": item.get("model", "lambert"), "item": dict(item),
                   "offset_db": float(gains_db[f"boundary:{i}"]), "share": share[f"boundary:{i}"],
                   "constrained": bool(constrained[f"boundary:{i}"])} for i, item in enumerate(items)]
    for i, (nu, ratio) in k_ratio.items():
        boundaries[i]["k_shape"] = nu
        boundaries[i]["k_median_correction_db"] = float(-10.0 * np.log10(ratio))
    with np.errstate(divide="ignore"):
        obs_db = 10 * np.log10(np.maximum(obs, 1e-300))
        fitted_db = 10 * np.log10(np.maximum(fitted, 1e-300))
        parts_db = {n: 10 * np.log10(np.maximum(c * parts[n], 1e-300)) for c, n in zip(coef, names)}
    onset_info = check_fls_bottom_onset(observation.ranges, obs_db, cfg)
    return FlsCalibration(
        boundaries,
        float(gains_db["noise"]) if np.isfinite(gains_db["noise"]) else None,
        bool(constrained["noise"]),
        reference_noise_level_db,
        observation.levels,
        held,
        rms,
        observation.ranges,
        obs_db,
        fitted_db,
        parts_db,
        estimated_bottom_onset_m=onset_info["estimated_bottom_onset_m"],
        expected_bottom_onset_m=onset_info["expected_bottom_onset_m"],
        geometry_warning=onset_info["geometry_warning"],
        bases=raw_bases,
    )


# --- sparse 1..N hydrophones (active & passive) --------------------------------------------------

def _parse_channels(channels) -> list[int] | None:
    if channels is None:
        return None
    if isinstance(channels, str):
        return [int(x.strip()) for x in channels.split(",") if x.strip()]
    return [int(x) for x in channels]


def _slice_record_channels(record: "core.PingRecord", keep: list[int]) -> "core.PingRecord":
    """Return a copy of `record` restricted to channel indices `keep`."""
    idx = [int(c) for c in keep]
    r = record.copy()
    s = r.samples
    kind = s.kind
    arr = np.asarray(s.array)
    if max(idx) >= arr.shape[0] or min(idx) < 0:
        raise ValueError(f"channel indices {idx} out of range for record with {arr.shape[0]} channels")
    s.array = np.ascontiguousarray(arr[idx])
    s.kind = kind
    r.samples = s

    geo = r.geometry
    rx_old = list(geo.rx)
    geo.rx = [rx_old[i] for i in idx]
    r.geometry = geo

    cal_old = record.calibration
    old_meta = record.metadata
    old_elem = list(old_meta.channel_element) if len(old_meta.channel_element) == arr.shape[0] else idx
    r.set_default_channel_tables()

    cal = r.calibration
    if len(cal_old.gain) == arr.shape[0]:
        cal.gain = [float(cal_old.gain[i]) for i in idx]
    if len(cal_old.phase) == arr.shape[0]:
        cal.phase = [float(cal_old.phase[i]) for i in idx]
    if len(cal_old.delay) == arr.shape[0]:
        cal.delay = [float(cal_old.delay[i]) for i in idx]
    if len(cal_old.position_offset) == arr.shape[0]:
        cal.position_offset = [tuple(float(v) for v in cal_old.position_offset[i]) for i in idx]
    r.calibration = cal

    meta = r.metadata
    meta.array_id = old_meta.array_id
    meta.mode = old_meta.mode
    meta.sequence = old_meta.sequence
    meta.sub_sequence = old_meta.sub_sequence
    meta.channel_element = [int(old_elem[i]) for i in idx]
    meta.channel_board = [0] * len(idx)
    b0 = core.Board()
    meta.boards = [b0]
    meta.hardware_gain_db = old_meta.hardware_gain_db
    meta.tvg_time = list(old_meta.tvg_time)
    meta.tvg_gain_db = list(old_meta.tvg_gain_db)
    meta.adc_bits = old_meta.adc_bits
    meta.adc_full_scale = old_meta.adc_full_scale
    meta.extra_json = old_meta.extra_json
    r.metadata = meta
    return r


def _normalise_sidecar_dict(raw_cfg: dict, wav_path: str | None = None, sidecar_dir: str | None = None) -> tuple[dict, dict]:
    """Accept both `WavSource` sidecar keys and ergonomic 4-hydrophone sidecar aliases
    (`rx_positions`, `fs`, `sound_speed`, `sensitivity_db`, `gain_db` / `channel_gain_db`).
    Returns `(wav_source_dict, calibration_meta)`."""
    cfg = copy.deepcopy(raw_cfg)
    meta: dict = {}

    if wav_path is not None:
        cfg["file"] = os.path.abspath(str(wav_path))
    elif sidecar_dir is not None:
        if "file" in cfg and not os.path.isabs(str(cfg["file"])):
            cfg["file"] = os.path.join(sidecar_dir, str(cfg["file"]))
        if "files" in cfg:
            cfg["files"] = [
                f if os.path.isabs(str(f)) else os.path.join(sidecar_dir, str(f))
                for f in cfg["files"]
            ]

    if "elements" not in cfg and "rx_positions" in cfg:
        cfg["elements"] = cfg.pop("rx_positions")
    if "sample_rate" not in cfg and "fs" in cfg:
        cfg["sample_rate"] = float(cfg.pop("fs"))
    if "sound_speed" in cfg:
        env = dict(cfg.get("environment") or {})
        env.setdefault("sound_speed", float(cfg.pop("sound_speed")))
        cfg["environment"] = env

    if "sensitivity_db" in cfg:
        meta["sensitivity_db"] = float(cfg["sensitivity_db"])
    elif "sensitivity_db_re_1v_upa" in cfg:
        meta["sensitivity_db"] = float(cfg["sensitivity_db_re_1v_upa"])

    if "gain_db" in cfg:
        meta["gain_db"] = float(cfg["gain_db"])
        cfg.setdefault("hardware_gain_db", float(cfg["gain_db"]))
    elif "channel_gain_db" in cfg:
        g_raw = cfg["channel_gain_db"]
        if isinstance(g_raw, (list, tuple)):
            meta["channel_gains_db"] = [float(v) for v in g_raw]
            meta["gain_db"] = float(np.mean(meta["channel_gains_db"]))
        else:
            meta["gain_db"] = float(g_raw)
        cfg.setdefault("hardware_gain_db", meta["gain_db"])
    elif "hardware_gain_db" in cfg:
        meta["gain_db"] = float(cfg["hardware_gain_db"])

    if "scale" in cfg:
        meta["scale"] = float(cfg["scale"])
    if "transmit" in cfg and isinstance(cfg["transmit"], dict):
        meta["transmit"] = copy.deepcopy(cfg["transmit"])
    return cfg, meta


def load_hydrophone_records(
    path,
    *,
    sidecar: str | Path | dict | None = None,
    channels=None,
    max_pings: int = 20,
) -> tuple[list, dict]:
    """Load active ping records from an `.h5` container or `.wav` + sidecar `.yaml`.

    Returns `(records, recording_meta)`. When `channels` subsets the file's channels, each
    returned `PingRecord` is sliced to `channels`.
    """
    from .sources import make_source
    from .sources.wav import WavSource

    ch_list = _parse_channels(channels)
    path_str = str(path) if path is not None else None
    ext = os.path.splitext(path_str)[1].lower() if path_str else ""
    meta: dict = {}

    if sidecar is not None or ext in (".yaml", ".yml"):
        sc_source = sidecar if sidecar is not None else path_str
        if isinstance(sc_source, dict):
            raw_sc = copy.deepcopy(sc_source)
            sc_dir = os.path.dirname(os.path.abspath(path_str)) if path_str else os.getcwd()
        else:
            sc_path = os.path.abspath(str(sc_source))
            sc_dir = os.path.dirname(sc_path)
            with open(sc_path, "r", encoding="utf-8") as f:
                raw_sc = yaml.load(f, Loader=_Loader)  # noqa: S506
        wav_arg = path_str if (path_str and ext == ".wav") else None
        norm_sc, meta = _normalise_sidecar_dict(raw_sc, wav_path=wav_arg, sidecar_dir=sc_dir)
        # If sidecar specifies per-channel relative gain trims, equalise to mean gain.
        ch_gains = meta.get("channel_gains_db")
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as tmp:
            tmp.write(format_overrides_yaml(norm_sc))
            tmp_name = tmp.name
        try:
            with WavSource(tmp_name) as src:
                records = [r for _, r in zip(range(int(max_pings)), src)]
        finally:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        if ch_gains is not None:
            mean_g = float(np.mean(ch_gains))
            trim = np.power(10.0, (np.asarray(ch_gains, dtype=np.float64) - mean_g) / 20.0)
            for rec in records:
                s = rec.samples
                if len(trim) == s.array.shape[0]:
                    kind = s.kind
                    s.array = (np.asarray(s.array, dtype=np.float32) / trim[:, None].astype(np.float32))
                    s.kind = kind
                    rec.samples = s
    elif ext in (".h5", ".hdf5"):
        with make_source({"type": "container", "path": path_str}) as src:
            records = [r for _, r in zip(range(int(max_pings)), src)]
    else:
        raise ValueError(f"{path}: expected .h5 container or .wav with --sidecar .yaml")

    if not records:
        raise ValueError(f"{path}: no ping records loaded")

    # Drop any board sync reference channels automatically when channels is not explicitly given.
    n_raw = int(records[0].samples.array.shape[0])
    dropped_refs = sorted({int(b.reference_channel) for b in records[0].metadata.boards if int(b.reference_channel) >= 0})
    if ch_list is not None:
        if max(ch_list) < n_raw and len(ch_list) < n_raw:
            records = [_slice_record_channels(r, ch_list) for r in records]
            meta["sliced_from_file_channels"] = ch_list
        else:
            # Caller recorded a 4-channel file and supplied `--channels` as indices into the full sonar config.
            meta["sonar_channel_indices"] = ch_list
    elif dropped_refs and len(dropped_refs) < n_raw:
        keep_hydro = [c for c in range(n_raw) if c not in dropped_refs]
        records = [_slice_record_channels(r, keep_hydro) for r in records]
        meta["sliced_from_file_channels"] = keep_hydro

    meta["n_records"] = len(records)
    meta["n_channels"] = int(records[0].samples.array.shape[0])
    meta["rx_lever_arms"] = [[float(v) for v in e.lever_arm] for e in records[0].geometry.rx]
    return records, meta


def _match_scenario_to_hydrophones(
    cfg: dict,
    *,
    records: list | None = None,
    rx_positions=None,
    channels=None,
    recording_meta: dict | None = None,
    extra_sonar_overrides: dict | None = None,
) -> tuple[dict, dict]:
    """Adapt `cfg`'s sonar configuration so simulated basis runs match the exact `M_real`
    hydrophone positions, waveform, sampling window, and receive sensitivity/gain."""
    from .sonar import PEAK_OVER_RMS_DB, SonarModel

    c = copy.deepcopy(cfg)
    base_sonar_cfg = load_sonar_config(c["sonar"], c.get("sonar_overrides"))
    full_sonar = SonarModel.from_config(base_sonar_cfg)
    m_sonar = full_sonar.n_elements

    ch_list = _parse_channels(channels)
    rec_meta = recording_meta or {}
    if ch_list is None and "sonar_channel_indices" in rec_meta:
        ch_list = list(rec_meta["sonar_channel_indices"])
    elif ch_list is None and "sliced_from_file_channels" in rec_meta:
        ch_list = list(rec_meta["sliced_from_file_channels"])

    if rx_positions is not None:
        pos_arr = np.asarray(rx_positions, dtype=np.float64)
        if pos_arr.ndim != 2 or pos_arr.shape[1] != 3:
            raise ValueError(f"rx_positions must have shape [M, 3], got {pos_arr.shape}")
        m_real = int(pos_arr.shape[0])
        used_channels = ch_list if (ch_list is not None and len(ch_list) == m_real) else list(range(m_real))
    elif records:
        rec0 = records[0]
        m_real = int(rec0.samples.array.shape[0])
        if ch_list is not None and len(ch_list) == m_real and max(ch_list) < m_sonar:
            pos_arr = np.asarray(full_sonar.positions[ch_list], dtype=np.float64)
            used_channels = list(ch_list)
        elif len(rec0.geometry.rx) == m_real:
            pos_arr = np.array([list(e.lever_arm) for e in rec0.geometry.rx], dtype=np.float64)
            used_channels = ch_list if (ch_list is not None and len(ch_list) == m_real) else list(range(m_real))
        else:
            used_channels = list(range(min(m_real, m_sonar)))
            pos_arr = np.asarray(full_sonar.positions[used_channels], dtype=np.float64)
    elif ch_list is not None:
        pos_arr = np.asarray(full_sonar.positions[ch_list], dtype=np.float64)
        m_real = int(pos_arr.shape[0])
        used_channels = list(ch_list)
    else:
        pos_arr = np.asarray(full_sonar.positions, dtype=np.float64)
        m_real = m_sonar
        used_channels = list(range(m_sonar))

    sonar_over: dict = copy.deepcopy(c.get("sonar_overrides") or {})
    is_subset = (m_real != m_sonar) or not np.allclose(
        pos_arr, full_sonar.positions[:m_real] if m_real <= m_sonar else np.zeros_like(pos_arr), atol=1.0e-6
    )

    pos_list = [[float(v) for v in row] for row in pos_arr]
    if is_subset:
        arr_patch: dict = {
            "layout": "explicit",
            "positions": pos_list,
            "origin": [0.0, 0.0, 0.0],
        }
        if "layouts" in base_sonar_cfg.get("array", {}):
            arr_patch["layout_choice"] = "_cal_subset"
            arr_patch["layouts"] = {"_cal_subset": {"layout": "explicit", "positions": pos_list, "origin": [0.0, 0.0, 0.0]}}
        rx_patch: dict = {"mux": None, "boards": [{"first": 0, "count": m_real}]}
        sonar_over = deep_merge(sonar_over, {"array": arr_patch, "receive": rx_patch})

    # Align receive window, sample_rate, sensitivity, gain, and transmit waveform when records/sidecar state them.
    if records:
        rec0 = records[0]
        rx_sync: dict = {}
        tx_sync: dict = {}
        s0 = rec0.samples
        rx_sync["kind"] = "baseband" if s0.is_complex() else "real"
        rx_sync["sample_rate"] = float(s0.sample_rate)
        rx_sync["window"] = {"start": float(s0.start_time), "samples": int(s0.n_samples)}
        if "sensitivity_db" in rec_meta:
            rx_sync["sensitivity_db"] = float(rec_meta["sensitivity_db"])
        if "gain_db" in rec_meta:
            rx_sync["gain_db"] = float(rec_meta["gain_db"])

        wf0 = rec0.transmit.waveform
        wf_type_map = {
            core.WaveformType.Cw: "cw",
            core.WaveformType.Lfm: "lfm",
            core.WaveformType.Hfm: "hfm",
            core.WaveformType.Gaussian: "gaussian",
        }
        if wf0.duration > 0.0 and wf0.type in wf_type_map:
            wf_patch: dict = {
                "type": wf_type_map[wf0.type],
                "f_start": float(wf0.f_start),
                "f_stop": float(wf0.f_stop),
                "duration": float(wf0.duration),
                "window_alpha": float(wf0.window_alpha),
            }
            if np.isfinite(wf0.source_level_db):
                wf_patch["source_level_db_rms"] = float(wf0.source_level_db) - PEAK_OVER_RMS_DB
                wf_patch["source_energy_db"] = None
            tx_sync["waveform"] = wf_patch
        if rec0.geometry.tx is not None:
            tx_sync["lever_arm"] = [float(v) for v in rec0.geometry.tx.lever_arm]
        sonar_over = deep_merge(sonar_over, {"receive": rx_sync, **({"transmit": tx_sync} if tx_sync else {})})

    if extra_sonar_overrides:
        sonar_over = deep_merge(sonar_over, extra_sonar_overrides)
    if sonar_over:
        c["sonar_overrides"] = sonar_over

    slice_info = {
        "n_channels_real": m_real,
        "n_channels_sonar": m_sonar,
        "channels": used_channels,
        "is_subset": bool(is_subset),
        "rx_positions": pos_list,
    }
    if m_real < m_sonar:
        slice_info["array_slice_note"] = (
            f"Simulated sonar array sliced from {m_sonar} to {m_real} hydrophones "
            f"(channels {used_channels}) to match the recording's exact geometry."
        )
    return c, slice_info


@dataclass
class HydrophoneObservation:
    """Matched-filtered per-channel envelope intensity profile I_obs(r) without beamforming."""
    ranges: np.ndarray
    profile: np.ndarray                        # Rayleigh-unbiased mean intensity vs range
    n_channels: int
    pings: int
    levels: str = "absolute"
    blanking_m: float = 0.0


def _compress_hydrophone_records(records: list, *, window: str = "none", backend=core.Backend.Host) -> list:
    """Copy and matched-filter each record (`to_baseband` + `pulse_compress` for LFM/HFM/CW/Arbitrary)."""
    copied = [r.copy() for r in records]
    has_pulse = any(float(r.transmit.waveform.duration) > 0.0 for r in copied)
    if has_pulse:
        recon.prepare(copied, compress=True, window=window, backend=backend)
    else:
        recon.ensure_baseband(copied, backend=backend)
    return copied


def observe_hydrophone_records(
    records,
    ranges=None,
    *,
    channels=None,
    levels: str = "absolute",
    bins: int = 80,
    blanking_m: float | None = None,
    window: str = "none",
    backend=core.Backend.Host,
) -> HydrophoneObservation:
    """Pulse-compress each hydrophone channel without spatial beamforming and compute the
    Rayleigh-unbiased multi-ping, multi-channel median envelope intensity curve `I_obs(r)`
    on a range grid `r = c t / 2` (excluding transmit blanking near `r < r_min`).
    """
    records = list(records)
    if not records:
        raise ValueError("observe_hydrophone_records: empty records list")
    ch_list = _parse_channels(channels)
    if ch_list is not None and len(ch_list) < records[0].samples.array.shape[0] and max(ch_list) < records[0].samples.array.shape[0]:
        records = [_slice_record_channels(r, ch_list) for r in records]

    comp = _compress_hydrophone_records(records, window=window, backend=backend)
    rec0 = comp[0]
    c = float(rec0.environment.sound_speed)
    fs = float(rec0.samples.sample_rate)
    t0 = float(rec0.samples.start_time)
    n_samp = int(rec0.samples.n_samples)
    t_dur = float(rec0.transmit.waveform.duration)
    t_end = t0 + n_samp / fs

    if blanking_m is None:
        r_blank = max(0.5 * c * t0 + 0.5, 0.5 * c * t_dur * 1.1)
    else:
        r_blank = float(blanking_m)
    r_max_valid = 0.5 * c * max(t_end - t_dur, t0 + 2.0 / fs) - 0.25

    t_vec = t0 + np.arange(n_samp, dtype=np.float64) / fs
    r_sample = 0.5 * c * t_vec

    if ranges is not None:
        r_req = np.asarray(ranges, dtype=np.float64)
        r_lo = max(float(r_req[0]), r_blank)
        r_hi = min(float(r_req[-1]), r_max_valid)
    else:
        r_lo = r_blank
        r_hi = r_max_valid
    if r_hi <= r_lo:
        r_lo = max(0.5 * c * t0, 0.1)
        r_hi = 0.5 * c * t_end

    # Stack [pings, channels, samples] power |y|^2.
    pwr_stack = np.stack([np.abs(np.asarray(r.samples.array, dtype=np.complex128)) ** 2 for r in comp], axis=0)
    in_span = (r_sample >= r_lo) & (r_sample <= r_hi)
    if int(in_span.sum()) < 4:
        in_span = np.ones_like(r_sample, dtype=bool)
    r_valid = r_sample[in_span]
    pwr_valid = pwr_stack[:, :, in_span]

    bins_eff = max(1, min(int(bins), len(r_valid)))
    edges = np.linspace(r_valid[0], r_valid[-1], bins_eff + 1)
    r_centres = 0.5 * (edges[:-1] + edges[1:])
    prof = np.zeros(bins_eff, dtype=np.float64)
    ln2 = float(np.log(2.0))

    for b_idx in range(bins_eff):
        if b_idx < bins_eff - 1:
            sel = (r_valid >= edges[b_idx]) & (r_valid < edges[b_idx + 1])
        else:
            sel = (r_valid >= edges[b_idx]) & (r_valid <= edges[b_idx + 1])
        if not np.any(sel):
            nearest = int(np.argmin(np.abs(r_valid - r_centres[b_idx])))
            sel = np.zeros_like(r_valid, dtype=bool)
            sel[nearest] = True
        vals = pwr_valid[:, :, sel].ravel()
        # For circular complex Gaussian reverberation + noise, |y|^2 ~ Exp(mean=mu) has exact
        # population median mu * ln(2), independent of ping/channel count while rejecting spikes.
        med_val = float(np.median(vals))
        prof[b_idx] = med_val / ln2 if med_val > 0.0 else float(np.mean(vals))

    return HydrophoneObservation(
        ranges=r_centres,
        profile=prof,
        n_channels=int(pwr_stack.shape[1]),
        pings=len(comp),
        levels=levels,
        blanking_m=float(r_lo),
    )


def estimate_hydrophone_multipath_geometry(
    records,
    scenario_cfg=None,
    *,
    channels=None,
    water_depth_m: float | None = None,
    sonar_depth_m: float | None = None,
    tolerance_m: float = 3.5,
    rel_tol: float = 0.20,
    min_step_db: float = 4.0,
    backend=core.Backend.Host,
) -> dict:
    """Detect early surface-bounce and first-bottom-bounce arrival ranges `(r_surf, r_bot)`
    from steps/peaks in the pulse-compressed channel-average envelope and check agreement
    with scenario `sonar_depth` and `water_depth`.
    """
    records = list(records)
    ch_list = _parse_channels(channels)
    if ch_list is not None and len(ch_list) < records[0].samples.array.shape[0] and max(ch_list) < records[0].samples.array.shape[0]:
        records = [_slice_record_channels(r, ch_list) for r in records]

    comp = _compress_hydrophone_records(records, backend=backend)
    rec0 = comp[0]
    c = float(rec0.environment.sound_speed)
    fs = float(rec0.samples.sample_rate)
    t0 = float(rec0.samples.start_time)
    n_samp = int(rec0.samples.n_samples)
    wf = rec0.transmit.waveform
    bw = abs(float(wf.f_stop) - float(wf.f_start))
    range_res = 0.5 * c / max(bw, 1.0 / max(float(wf.duration), 1.0e-3))

    cfg = None
    if scenario_cfg is not None:
        cfg = load_scenario_config(scenario_cfg) if isinstance(scenario_cfg, str) else copy.deepcopy(scenario_cfg)
        _sonar, z_s_cfg, z_b_cfg, z_surf_cfg, _c_cfg = _scenario_sonar_and_depths(cfg)
    else:
        z_s_cfg = float(rec0.geometry.rx_pose.position[2])
        wd_rec = float(rec0.environment.water_depth)
        z_b_cfg = wd_rec if np.isfinite(wd_rec) and wd_rec > z_s_cfg else None
        z_surf_cfg = 0.0

    z_sonar = float(sonar_depth_m) if sonar_depth_m is not None else float(z_s_cfg)
    z_bottom = float(water_depth_m) if water_depth_m is not None else z_b_cfg
    has_surface = z_surf_cfg is not None and z_sonar > float(z_surf_cfg)
    has_bottom = z_bottom is not None and float(z_bottom) > z_sonar

    # Account for vertical offset between TX projector and RX hydrophone array.
    tx_z = float(rec0.tx_position()[2])
    rx_z = float(np.mean(rec0.rx_positions()[:, 2]))
    z_eff = 0.5 * (tx_z + rx_z) if (abs(tx_z) > 1e-6 or abs(rx_z) > 1e-6) else z_sonar

    expected_r_surf = float(z_eff - float(z_surf_cfg or 0.0)) if has_surface else None
    expected_r_bot = float(float(z_bottom) - z_eff) if has_bottom else None

    r_vec = 0.5 * c * (t0 + np.arange(n_samp, dtype=np.float64) / fs)
    dr = float(r_vec[1] - r_vec[0]) if len(r_vec) > 1 else 0.1

    # Blank direct TX->RX coupling and transmit pulse if start_time <= 0.
    tx_rx_sep = float(np.max(np.linalg.norm(rec0.rx_positions() - np.asarray(rec0.tx_position())[None, :], axis=1)))
    r_min_valid = max(float(r_vec[0]), 0.5 * tx_rx_sep + 2.0 * range_res, 1.5)
    valid = r_vec >= r_min_valid
    r_sub = r_vec[valid]

    mean_pwr = np.mean([np.mean(np.abs(np.asarray(r.samples.array, dtype=np.complex128)) ** 2, axis=0) for r in comp], axis=0)[valid]
    env_db = 10.0 * np.log10(np.maximum(mean_pwr, 1.0e-300))

    # Two-sided sliding median step detector S(r) = median(L[r..r+W]) - median(L[r-W..r]).
    win_m = max(2.0, 3.0 * range_res)
    w_bins = max(3, int(round(win_m / max(dr, 1.0e-6))))
    step_db = np.zeros_like(env_db)
    for k in range(w_bins, len(env_db) - w_bins):
        step_db[k] = float(np.median(env_db[k : k + w_bins]) - np.median(env_db[k - w_bins : k]))

    # Extract local maxima of step_db >= min_step_db separated by at least max(2.5 m, win_m).
    sep_bins = max(w_bins, int(round(2.5 / max(dr, 1.0e-6))))
    candidates: list[tuple[float, float]] = []
    work = step_db.copy()
    while True:
        k_best = int(np.argmax(work))
        val = float(work[k_best])
        if val < float(min_step_db):
            break
        candidates.append((float(r_sub[k_best]), val))
        lo_z = max(0, k_best - sep_bins)
        hi_z = min(len(work), k_best + sep_bins + 1)
        work[lo_z:hi_z] = 0.0
        if len(candidates) >= 6:
            break
    candidates.sort(key=lambda t: t[0])

    # Also compute envelope autocorrelation cepstrum/lag peak for multipath echo spacing diagnostics.
    centered = env_db - np.median(env_db)
    acf = np.fft.irfft(np.abs(np.fft.rfft(centered, n=2 * len(centered))) ** 2)[: len(centered)]
    acf = acf / max(float(acf[0]), 1.0e-12)
    min_lag = max(2, int(round(2.0 * range_res / max(dr, 1.0e-6))))
    dominant_lag_m = float(np.argmax(acf[min_lag : min(len(acf), min_lag + int(round(80.0 / max(dr, 1e-6))))]) + min_lag) * dr if len(acf) > min_lag + 2 else None

    r_win_lo = float(r_sub[w_bins]) if len(r_sub) > 2 * w_bins else float(r_vec[0])
    r_win_hi = float(r_sub[-w_bins - 1]) if len(r_sub) > 2 * w_bins else float(r_vec[-1])

    est_surf = None
    est_bot = None
    if candidates:
        if has_surface and has_bottom and len(candidates) >= 2:
            c2 = sorted(candidates[:2], key=lambda t: t[0])
            if expected_r_surf <= expected_r_bot:
                est_surf, est_bot = c2[0][0], c2[1][0]
            else:
                est_bot, est_surf = c2[0][0], c2[1][0]
        elif has_bottom and not has_surface:
            # Strongest early step is the first bottom bounce.
            strongest = max(candidates[:2], key=lambda t: t[1])
            est_bot = strongest[0]
        elif has_surface and not has_bottom:
            strongest = max(candidates[:2], key=lambda t: t[1])
            est_surf = strongest[0]
        elif has_surface and has_bottom and len(candidates) == 1:
            only_r = candidates[0][0]
            # If expected_r_surf is outside window (e.g. blanked) or bottom is clearly the single step:
            if expected_r_surf < r_win_lo:
                est_bot = only_r
            elif expected_r_bot < r_win_lo:
                est_surf = only_r
            else:
                # Assign to whichever expected bounce is closer unless only_r is far from both,
                # in which case assign to the stronger boundary (usually bottom).
                d_s = abs(only_r - expected_r_surf)
                d_b = abs(only_r - expected_r_bot)
                tol_s = max(float(tolerance_m), float(rel_tol) * expected_r_surf)
                if d_s <= tol_s and d_s < d_b:
                    est_surf = only_r
                else:
                    est_bot = only_r

    warnings_list: list[str] = []
    if expected_r_surf is not None and r_win_lo <= expected_r_surf <= r_win_hi and est_surf is not None:
        tol_s = max(float(tolerance_m), float(rel_tol) * expected_r_surf)
        if abs(est_surf - expected_r_surf) > tol_s:
            warnings_list.append(
                f"Surface-bounce onset at {est_surf:.1f} m disagrees with scenario sonar_depth "
                f"{expected_r_surf:.1f} m by {est_surf - expected_r_surf:+.1f} m."
            )

    if expected_r_bot is not None:
        tol_b = max(float(tolerance_m), float(rel_tol) * expected_r_bot)
        if est_bot is not None:
            # Check when either expected_r_bot or est_bot lies inside the observable window.
            if (r_win_lo <= expected_r_bot <= r_win_hi) or (r_win_lo <= est_bot <= r_win_hi):
                if abs(est_bot - expected_r_bot) > tol_b:
                    implied_wd = z_eff + est_bot
                    warnings_list.append(
                        f"First bottom-bounce arrival at {est_bot:.1f} m (implying water_depth ~ {implied_wd:.1f} m "
                        f"at sonar_depth {z_eff:.1f} m) disagrees with scenario expected bottom bounce "
                        f"{expected_r_bot:.1f} m (water_depth {float(z_bottom):.1f} m) by {est_bot - expected_r_bot:+.1f} m."
                    )
        elif r_win_lo + tol_b < expected_r_bot < r_win_hi - tol_b and not candidates:
            warnings_list.append(
                f"No bottom-bounce onset step (>={min_step_db:.1f} dB) detected inside [{r_win_lo:.1f}, {r_win_hi:.1f}] m "
                f"where scenario expects bottom bounce at {expected_r_bot:.1f} m (water_depth {float(z_bottom):.1f} m)."
            )

    geometry_warning = " ".join(warnings_list) if warnings_list else None
    est_wd = float(z_eff + est_bot) if est_bot is not None else None
    return {
        "estimated_surface_range_m": est_surf,
        "expected_surface_range_m": expected_r_surf,
        "estimated_bottom_range_m": est_bot,
        "expected_bottom_range_m": expected_r_bot,
        "estimated_water_depth_m": est_wd,
        "scenario_water_depth_m": None if z_bottom is None else float(z_bottom),
        "scenario_sonar_depth_m": float(z_eff),
        "detected_onsets_m": [{"range_m": r_c, "step_db": s_c} for r_c, s_c in candidates],
        "observable_range_window_m": [r_win_lo, r_win_hi],
        "autocorr_dominant_lag_m": dominant_lag_m,
        "geometry_ok": geometry_warning is None,
        "geometry_warning": geometry_warning,
    }


def _array_axes(rx_positions: np.ndarray, boresight=None) -> tuple[np.ndarray, np.ndarray]:
    """Return orthonormal `(forward, across)` unit vectors in the same frame as `rx_positions`."""
    pos = np.asarray(rx_positions, dtype=np.float64)
    origin = pos.mean(axis=0)
    centred = pos - origin
    if boresight is not None:
        fwd = np.asarray(boresight, dtype=np.float64)
        fwd = fwd / max(np.linalg.norm(fwd), 1.0e-12)
    else:
        fwd = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if len(pos) >= 2 and np.linalg.norm(centred) > 1.0e-9:
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        acr = vt[0] - fwd * (vt[0] @ fwd)
        if np.linalg.norm(acr) < 1.0e-6:
            # Boresight was parallel to principal axis; choose orthogonal horizontal axis.
            cand = np.array([1.0, 0.0, 0.0]) if abs(fwd[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            acr = cand - fwd * (cand @ fwd)
        acr = acr / np.linalg.norm(acr)
        if (pos[-1] - pos[0]) @ acr < 0.0:
            acr = -acr
    else:
        cand = np.array([1.0, 0.0, 0.0]) if abs(fwd[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        acr = cand - fwd * (cand @ fwd)
        acr = acr / np.linalg.norm(acr)
    return fwd, acr


def _solve_gcc_phat_tdoa(
    segments: list[np.ndarray],
    sample_rate: float,
    rx_positions: np.ndarray,
    sound_speed: float,
    *,
    center_frequency: float = 0.0,
    boresight=None,
    f_band: tuple[float, float] | None = None,
    interp_factor: int = 16,
    snr_threshold: float = 4.5,
) -> dict:
    """Broadband GCC-PHAT time-delay-of-arrival across all M(M-1)/2 baselines and least-squares
    bearing/unit-vector solver (`(p_j - p_i) . u / c = tau_ij`).
    """
    pos = np.asarray(rx_positions, dtype=np.float64)
    m_ch = int(pos.shape[0])
    if m_ch < 2 or not segments:
        return {
            "n_baselines": 0,
            "directional_detected": False,
            "dominant_bearing_deg": None,
            "unit_arrival_vector": None,
            "tdoa_consistency_rms_s": None,
            "mean_peak_snr": 0.0,
            "baselines": [],
            "port_starboard_ambiguous": True,
        }

    is_complex = any(np.iscomplexobj(seg) for seg in segments)
    fs = float(sample_rate)
    c = float(sound_speed)

    # Accumulate cross-spectra across blocks so multi-second / multi-ping captures average cleanly.
    seg_len = min(int(s.shape[1]) for s in segments)
    nfft_base = min(4096, max(32, 1 << int(np.floor(np.log2(max(seg_len, 32))))))
    hop = max(1, nfft_base // 2)
    win = np.hanning(nfft_base + 1)[:nfft_base]

    if is_complex:
        f_bb = np.fft.fftfreq(nfft_base, 1.0 / fs)
        f_phys = float(center_frequency) + f_bb
    else:
        f_phys = np.fft.rfftfreq(nfft_base, 1.0 / fs)

    if f_band is not None:
        band_mask = (f_phys >= float(f_band[0])) & (f_phys <= float(f_band[1]))
    elif is_complex:
        band_mask = np.abs(f_phys - float(center_frequency)) <= 0.42 * fs
    else:
        band_mask = (f_phys >= max(50.0, 0.02 * 0.5 * fs)) & (f_phys <= 0.46 * fs)
    if not np.any(band_mask):
        band_mask = np.ones_like(f_phys, dtype=bool)
        if not is_complex:
            band_mask[0] = False

    n_freq = len(f_phys)
    g_acc = np.zeros((m_ch, m_ch, n_freq), dtype=np.complex128)
    n_blocks = 0
    for seg in segments:
        x = np.asarray(seg, dtype=np.complex128 if is_complex else np.float64)
        x = x - np.mean(x, axis=1, keepdims=True)
        if x.shape[1] < nfft_base:
            pad = np.zeros((m_ch, nfft_base), dtype=x.dtype)
            pad[:, : x.shape[1]] = x
            xf = np.fft.fft(pad, axis=1) if is_complex else np.fft.rfft(pad, axis=1)
            g_acc += np.einsum("af,bf->abf", xf, np.conj(xf))
            n_blocks += 1
        else:
            for s0 in range(0, x.shape[1] - nfft_base + 1, hop):
                blk = x[:, s0 : s0 + nfft_base] * win[None, :]
                xf = np.fft.fft(blk, axis=1) if is_complex else np.fft.rfft(blk, axis=1)
                g_acc += np.einsum("af,bf->abf", xf, np.conj(xf))
                n_blocks += 1

    eff_interp = max(int(interp_factor), (256 // nfft_base) * int(interp_factor))
    n_interp = eff_interp * nfft_base
    dt_fine = 1.0 / (float(eff_interp) * fs)
    lags = (np.arange(n_interp) - (n_interp // 2)) * dt_fine

    d_rows = []
    tau_vals = []
    weights = []
    snrs = []
    baselines_out = []

    bw_span = float(np.ptp(f_phys[band_mask])) if np.any(band_mask) else 0.0
    for i in range(m_ch):
        for j in range(i + 1, m_ch):
            d_vec = pos[j] - pos[i]
            d_norm = float(np.linalg.norm(d_vec))
            g_ij = g_acc[i, j].copy()
            phat = np.zeros_like(g_ij)
            mag = np.abs(g_ij)
            valid_f = band_mask & (mag > 1.0e-30)
            phat[valid_f] = g_ij[valid_f] / mag[valid_f]

            if is_complex:
                # Zero-pad negative/positive baseband frequencies symmetrically in FFT order.
                padded = np.zeros(n_interp, dtype=np.complex128)
                half = nfft_base // 2
                padded[:half] = phat[:half]
                padded[-(nfft_base - half) :] = phat[half:]
                cc_raw_shift = np.fft.fftshift(np.fft.ifft(padded) * n_interp)
                # Restore passband carrier phase exp(+i 2 pi fc tau) when half-wavelength or wideband unambiguous.
                if float(center_frequency) > 0.0 and (
                    d_norm <= 0.55 * c / float(center_frequency) or bw_span >= 0.20 * float(center_frequency)
                ):
                    cc_shift = np.real(cc_raw_shift * np.exp(1j * 2.0 * np.pi * float(center_frequency) * lags))
                else:
                    cc_shift = np.abs(cc_raw_shift)
            else:
                cc_full = np.fft.irfft(phat, n=n_interp) * (0.5 * n_interp)
                cc_shift = np.fft.fftshift(cc_full)
            tau_max = d_norm / c + 2.0 / fs
            in_gate = np.abs(lags) <= tau_max
            if not np.any(in_gate):
                in_gate[n_interp // 2] = True

            gate_idx = np.flatnonzero(in_gate)
            sub = cc_shift[gate_idx]
            k_rel = int(np.argmax(sub))
            k_pk = int(gate_idx[k_rel])
            pk_val = float(cc_shift[k_pk])

            # Parabolic sub-bin refinement around peak.
            tau_hat = float(lags[k_pk])
            if 0 < k_pk < n_interp - 1:
                y_m, y_0, y_p = float(cc_shift[k_pk - 1]), float(cc_shift[k_pk]), float(cc_shift[k_pk + 1])
                denom = y_m - 2.0 * y_0 + y_p
                if denom < -1.0e-12:
                    delta = 0.5 * (y_m - y_p) / denom
                    tau_hat += float(np.clip(delta, -0.5, 0.5)) * dt_fine
            tau_hat = float(np.clip(tau_hat, -d_norm / c if d_norm > 0 else 0.0, d_norm / c if d_norm > 0 else 0.0))

            # Peak-to-floor SNR outside +/- 2 raw samples around peak.
            guard = max(2 * int(interp_factor), 4)
            bg_mask = np.ones(n_interp, dtype=bool)
            bg_mask[max(0, k_pk - guard) : min(n_interp, k_pk + guard + 1)] = False
            bg_rms = float(np.sqrt(np.mean(np.abs(cc_shift[bg_mask]) ** 2))) if np.any(bg_mask) else 1.0e-12
            snr = pk_val / max(bg_rms, 1.0e-12)

            d_rows.append(d_vec)
            tau_vals.append(tau_hat)
            weights.append(max(d_norm, 1.0e-4) * max(snr, 0.1))
            snrs.append(snr)
            baselines_out.append({
                "pair": [i, j],
                "spacing_m": d_norm,
                "tau_s": tau_hat,
                "peak_snr": snr,
            })

    d_mat = np.asarray(d_rows, dtype=np.float64)
    tau_arr = np.asarray(tau_vals, dtype=np.float64)
    w_arr = np.sqrt(np.asarray(weights, dtype=np.float64))
    mean_snr = float(np.mean(snrs))

    fwd, acr = _array_axes(pos, boresight=boresight)
    nrm = np.cross(fwd, acr)

    # Project baseline vectors into (forward, across, normal) array coordinates.
    d_fa = np.column_stack([d_mat @ fwd, d_mat @ acr, d_mat @ nrm])
    svals_2d = np.linalg.svd(d_fa[:, :2], compute_uv=False)
    planar_2d = len(svals_2d) >= 2 and svals_2d[1] > 0.05 * max(svals_2d[0], 1.0e-12)

    if planar_2d:
        # 2-D / 3-D array resolves full 360-deg azimuth unambiguously.
        svals_3d = np.linalg.svd(d_fa, compute_uv=False)
        if len(svals_3d) >= 3 and svals_3d[2] > 0.05 * svals_3d[0]:
            sol, *_ = np.linalg.lstsq(d_fa * w_arr[:, None], (c * tau_arr) * w_arr, rcond=None)
            n_sol = float(np.linalg.norm(sol))
            u_fa = sol / n_sol if n_sol > 1.0 else sol
        else:
            sol2, *_ = np.linalg.lstsq(d_fa[:, :2] * w_arr[:, None], (c * tau_arr) * w_arr, rcond=None)
            n2 = float(np.linalg.norm(sol2))
            if n2 > 1.0:
                sol2 = sol2 / n2
            u_fa = np.array([sol2[0], sol2[1], 0.0], dtype=np.float64)
        bearing_rad = float(np.arctan2(u_fa[1], u_fa[0]))
        ambiguous = False
    else:
        # 1-D line array along `across`: solve cone sin(bearing) = u_across, forward hemisphere.
        d_acr = d_fa[:, 1]
        denom = float(np.sum((w_arr * d_acr) ** 2))
        u_acr = float(np.sum((w_arr**2) * d_acr * (c * tau_arr)) / max(denom, 1.0e-12))
        u_acr = float(np.clip(u_acr, -1.0, 1.0))
        u_fwd = float(np.sqrt(max(0.0, 1.0 - u_acr * u_acr)))
        u_fa = np.array([u_fwd, u_acr, 0.0], dtype=np.float64)
        bearing_rad = float(np.arctan2(u_acr, u_fwd))
        ambiguous = True

    u_vec = u_fa[0] * fwd + u_fa[1] * acr + u_fa[2] * nrm
    u_norm = float(np.linalg.norm(u_vec))
    if u_norm > 1.0e-12:
        u_vec = u_vec / u_norm

    tau_pred = (d_mat @ u_vec) / c
    consistency_rms = float(np.sqrt(np.mean((tau_pred - tau_arr) ** 2)))
    max_transit = float(np.max(np.linalg.norm(d_mat, axis=1))) / max(c, 1.0)
    consistent = consistency_rms <= max(0.35 * max_transit, 2.5 / fs)
    detected = bool(mean_snr >= float(snr_threshold) and consistent)

    return {
        "n_baselines": len(baselines_out),
        "directional_detected": detected,
        "dominant_bearing_deg": float(np.degrees(bearing_rad)) if detected else None,
        "candidate_bearing_deg": float(np.degrees(bearing_rad)),
        "unit_arrival_vector": [float(v) for v in u_vec],
        "tdoa_consistency_rms_s": consistency_rms,
        "mean_peak_snr": mean_snr,
        "n_blocks": n_blocks,
        "port_starboard_ambiguous": ambiguous,
        "baselines": baselines_out,
    }


def compute_pairwise_coherence(
    records_or_audio,
    *,
    sample_rate: float | None = None,
    rx_positions=None,
    sound_speed: float = NOMINAL_SOUND_SPEED,
    channels=None,
    center_frequency: float = 0.0,
    boresight=None,
    tail_fraction: float = 0.4,
    f_band: tuple[float, float] | None = None,
    nfft: int = 256,
) -> dict:
    """Compute complex cross-spectral coherence `gamma_ij(f)` across all M(M-1)/2 hydrophone pairs,
    diffuse isotropic `sinc(2 f d_ij / c)` residual in the tail window (verifying element spacing
    `d_ij` and sound speed `c`), and GCC-PHAT dominant echo/source bearing if present.
    """
    ch_list = _parse_channels(channels)
    tail_segs: list[np.ndarray] = []
    full_segs: list[np.ndarray] = []

    if isinstance(records_or_audio, (list, tuple)) and len(records_or_audio) > 0 and hasattr(records_or_audio[0], "samples"):
        recs = list(records_or_audio)
        if ch_list is not None and len(ch_list) < recs[0].samples.array.shape[0] and max(ch_list) < recs[0].samples.array.shape[0]:
            recs = [_slice_record_channels(r, ch_list) for r in recs]
        rec0 = recs[0]
        fs = float(rec0.samples.sample_rate) if sample_rate is None else float(sample_rate)
        fc = float(rec0.samples.center_frequency) if rec0.samples.is_complex() else float(center_frequency)
        c = float(rec0.environment.sound_speed) if sound_speed == NOMINAL_SOUND_SPEED else float(sound_speed)
        pos = np.asarray(rx_positions if rx_positions is not None else [list(e.lever_arm) for e in rec0.geometry.rx], dtype=np.float64)
        if boresight is None and len(rec0.geometry.rx) > 0:
            boresight = np.asarray(rec0.geometry.rx[0].boresight, dtype=np.float64)
        wf = rec0.transmit.waveform
        if f_band is None and wf.duration > 0.0:
            f0, f1 = float(wf.f_start), float(wf.f_stop)
            bw = max(abs(f1 - f0), 2.0 / max(float(wf.duration), 1.0e-3))
            f_lo, f_hi = min(f0, f1) - 0.25 * bw, max(f0, f1) + 0.25 * bw
            f_band = (max(50.0, f_lo), f_hi)
        t_dur = float(wf.duration)
        tdoa_fs = fs
        tdoa_fc = fc
        comp_echo_segs = None
        if t_dur > 0.0:
            # Locate strongest discrete echo above local reverberation background via matched-filtered envelope.
            comp_recs = _compress_hydrophone_records(recs)
            c0 = comp_recs[0]
            fs_c = float(c0.samples.sample_rate)
            t0_c = float(c0.samples.start_time)
            env_mean = np.mean([np.mean(np.abs(np.asarray(rc.samples.array, dtype=np.complex128)) ** 2, axis=0) for rc in comp_recs], axis=0)
            env_db = 10.0 * np.log10(np.maximum(env_mean, 1.0e-300))
            i_guard = max(0, int(round(max(t_dur * 1.2 - t0_c, 0.0) * fs_c)))
            if i_guard < len(env_db) - 8:
                sub_db = env_db[i_guard:]
                w_bg = min(len(sub_db) | 1, max(15, int(round(0.015 * fs_c)) | 1))
                bg_db = median_filter(sub_db, size=w_bg, mode="nearest")
                prominence = sub_db - bg_db
                k_pk = int(np.argmax(prominence))
                if float(prominence[k_pk]) >= 5.0:
                    idx_pk = i_guard + k_pk
                    half_w = max(16, int(round(1.5e-3 * fs_c)))
                    n_c = int(c0.samples.n_samples)
                    s_lo, s_hi = max(0, idx_pk - half_w), min(n_c, idx_pk + half_w)
                    if s_hi - s_lo >= 16:
                        comp_echo_segs = [np.asarray(rc.samples.array)[:, s_lo:s_hi] for rc in comp_recs]
                        tdoa_fs = fs_c
                        tdoa_fc = float(c0.samples.center_frequency)
        for r in recs:
            arr = np.asarray(r.samples.array)
            n_tot = arr.shape[1]
            i_tail = max(0, int(round((1.0 - np.clip(float(tail_fraction), 0.1, 1.0)) * n_tot)))
            tail_segs.append(arr[:, i_tail:])
            i_post = min(n_tot // 2, max(0, int(round((t_dur - float(r.samples.start_time)) * fs))))
            full_segs.append(arr[:, i_post:])
        if comp_echo_segs is not None:
            full_segs = comp_echo_segs
    else:
        arr = np.atleast_2d(np.asarray(records_or_audio))
        if ch_list is not None:
            arr = arr[ch_list]
        if sample_rate is None or rx_positions is None:
            raise ValueError("compute_pairwise_coherence: provide sample_rate and rx_positions when passing a raw array")
        fs = float(sample_rate)
        fc = float(center_frequency)
        tdoa_fs = fs
        tdoa_fc = fc
        c = float(sound_speed)
        pos = np.asarray(rx_positions, dtype=np.float64)
        if ch_list is not None and len(pos) > len(ch_list):
            pos = pos[ch_list]
        n_tot = arr.shape[1]
        i_tail = max(0, int(round((1.0 - np.clip(float(tail_fraction), 0.1, 1.0)) * n_tot)))
        tail_segs = [arr[:, i_tail:]]
        full_segs = [arr]

    m_ch = int(pos.shape[0])
    if m_ch < 2:
        return {
            "n_channels": m_ch,
            "n_pairs": 0,
            "frequencies_hz": np.array([], dtype=np.float64),
            "pairs": [],
            "isotropic_rms_residual": None,
            "dominant_echo_bearing_deg": None,
            "tdoa_consistency_rms_s": None,
        }

    is_complex = any(np.iscomplexobj(s) for s in tail_segs)
    min_len = min(int(s.shape[1]) for s in tail_segs)
    nfft_eff = min(int(nfft), max(32, 1 << int(np.floor(np.log2(max(min_len, 32))))))
    hop = max(1, nfft_eff // 2)
    win = np.hanning(nfft_eff + 1)[:nfft_eff]

    if is_complex:
        f_grid = fc + np.fft.fftfreq(nfft_eff, 1.0 / fs)
        order = np.argsort(f_grid)
        f_sorted = f_grid[order]
    else:
        f_sorted = np.fft.rfftfreq(nfft_eff, 1.0 / fs)
        order = np.arange(len(f_sorted))

    s_csd = np.zeros((len(f_sorted), m_ch, m_ch), dtype=np.complex128)
    n_avg = 0
    for seg in tail_segs:
        x = np.asarray(seg, dtype=np.complex128 if is_complex else np.float64)
        x = x - np.mean(x, axis=1, keepdims=True)
        if x.shape[1] < nfft_eff:
            pad = np.zeros((m_ch, nfft_eff), dtype=x.dtype)
            pad[:, : x.shape[1]] = x
            xf = np.fft.fft(pad, axis=1)[:, order] if is_complex else np.fft.rfft(pad, axis=1)
            s_csd += np.einsum("af,bf->fab", xf, np.conj(xf))
            n_avg += 1
        else:
            for s0 in range(0, x.shape[1] - nfft_eff + 1, hop):
                blk = x[:, s0 : s0 + nfft_eff] * win[None, :]
                xf = np.fft.fft(blk, axis=1)[:, order] if is_complex else np.fft.rfft(blk, axis=1)
                s_csd += np.einsum("af,bf->fab", xf, np.conj(xf))
                n_avg += 1
    s_csd /= max(n_avg, 1)

    if f_band is not None:
        keep_f = (f_sorted >= float(f_band[0])) & (f_sorted <= float(f_band[1]))
    elif is_complex:
        keep_f = (f_sorted > 0.0) & (np.abs(f_sorted - fc) <= 0.42 * fs)
    else:
        keep_f = (f_sorted >= max(50.0, 0.03 * 0.5 * fs)) & (f_sorted <= 0.45 * fs)
    if not np.any(keep_f):
        keep_f = f_sorted > 0.0

    f_eval = f_sorted[keep_f]
    s_eval = s_csd[keep_f]
    diag = np.sqrt(np.maximum(np.real(np.einsum("fcc->fc", s_eval)), 1.0e-300))
    gamma = s_eval / (diag[:, :, None] * diag[:, None, :])

    pairs_out = []
    sq_errs = []
    for i in range(m_ch):
        for j in range(i + 1, m_ch):
            d_ij = float(np.linalg.norm(pos[j] - pos[i]))
            g_emp = gamma[:, i, j]
            g_iso = np.sinc(2.0 * f_eval * d_ij / c)
            res = float(np.sqrt(np.mean(np.abs(np.real(g_emp) - g_iso) ** 2)))
            sq_errs.append(np.abs(np.real(g_emp) - g_iso) ** 2)
            pairs_out.append({
                "pair": [i, j],
                "spacing_m": d_ij,
                "mean_coherence_real": float(np.mean(np.real(g_emp))),
                "mean_isotropic_expected": float(np.mean(g_iso)),
                "isotropic_rms_residual": res,
                "coherence": g_emp,
                "isotropic_expected": g_iso,
            })

    iso_rms = float(np.sqrt(np.mean(np.concatenate(sq_errs)))) if sq_errs else None
    tdoa = _solve_gcc_phat_tdoa(
        full_segs,
        tdoa_fs,
        pos,
        c,
        center_frequency=tdoa_fc,
        boresight=boresight,
        f_band=f_band,
    )

    spacing_warning = None
    if iso_rms is not None and iso_rms > 0.35 and not tdoa["directional_detected"]:
        spacing_warning = (
            f"Tail pairwise coherence deviates from isotropic sinc(2 f d / c) by {iso_rms:.2f} RMS; "
            f"check hydrophone spacing d_ij, sound_speed ({c:.1f} m/s), or uncorrelated self-noise."
        )

    return {
        "n_channels": m_ch,
        "n_pairs": len(pairs_out),
        "n_welch_blocks": n_avg,
        "frequencies_hz": f_eval,
        "pairs": pairs_out,
        "isotropic_rms_residual": iso_rms,
        "dominant_echo_bearing_deg": tdoa["dominant_bearing_deg"],
        "candidate_echo_bearing_deg": tdoa["candidate_bearing_deg"],
        "directional_echo_detected": tdoa["directional_detected"],
        "tdoa_consistency_rms_s": tdoa["tdoa_consistency_rms_s"],
        "gcc_phat_mean_snr": tdoa["mean_peak_snr"],
        "spacing_warning": spacing_warning,
    }


@dataclass
class HydrophoneCalibrationResult:
    """Result of active sparse-hydrophone NNLS reverberation & ambient-noise calibration."""
    boundaries: list
    noise_offset_db: float | None
    noise_constrained: bool
    reference_noise_level_db: float
    fitted_noise_level_db: float | None
    fitted_sound_speed_m_s: float | None
    levels: str
    anchor: str | None
    rms_residual_db: float
    n_channels: int
    channels: list[int]
    sonar_n_channels: int
    scenario_overrides: dict
    diagnostics: dict
    geometry_warning: str | None = None
    ranges: np.ndarray = field(repr=False, default=None)
    observed_db: np.ndarray = field(repr=False, default=None)
    fitted_db: np.ndarray = field(repr=False, default=None)
    parts_db: dict = field(repr=False, default=None)

    @property
    def fit_rms_db(self) -> float:
        return self.rms_residual_db

    def overrides(self) -> dict:
        return copy.deepcopy(self.scenario_overrides)

    def report(self) -> str:
        lines = []
        if self.geometry_warning:
            lines.append(f"WARNING (geometry): {self.geometry_warning}")
        subset_txt = (
            f"{self.n_channels} hydrophones (subset {self.channels} of {self.sonar_n_channels})"
            if self.n_channels != self.sonar_n_channels
            else f"{self.n_channels} hydrophones"
        )
        lines.append(
            f"hydrophones (active): {subset_txt}, levels={self.levels}"
            + (f" (held fixed: {self.anchor})" if self.anchor else "")
        )
        lines.append(
            f"fit: {self.rms_residual_db:.2f} dB RMS over {len(self.ranges)} range bins "
            f"from {self.ranges[0]:.1f} to {self.ranges[-1]:.1f} m"
        )
        if self.fitted_sound_speed_m_s is not None:
            lines.append(f"fitted sound speed: {self.fitted_sound_speed_m_s:.1f} m/s")
        for b in self.boundaries:
            what = f"boundary at z = {b['boundary_z']:g} m ({b['model']})"
            if b["constrained"]:
                lines.append(f"{what}: move by {b['offset_db']:+.1f} dB (up to {100 * b['share']:.0f}% of the profile)"
                             + (f"; K shape {b['k_shape']:.2f}: median correction {b['k_median_correction_db']:+.2f} dB"
                                if b.get("k_shape") is not None else ""))
            else:
                lines.append(f"{what}: not constrained by this log (at most {100 * b['share']:.0f}% of the profile)")
        if self.noise_constrained and self.fitted_noise_level_db is not None:
            lines.append(
                f"ambient noise: {self.fitted_noise_level_db:.1f} dB re 1 uPa^2/Hz at the centre frequency"
                + ("" if self.levels == "absolute" else " (relative to the held term)")
            )
        else:
            lines.append("ambient noise: not constrained by this log")
        coh = self.diagnostics.get("pairwise_coherence") or {}
        if coh.get("isotropic_rms_residual") is not None:
            lines.append(
                f"pairwise coherence ({coh['n_pairs']} pairs): isotropic sinc residual {coh['isotropic_rms_residual']:.3f} RMS"
                + (
                    f", dominant echo bearing {coh['dominant_echo_bearing_deg']:+.1f} deg"
                    if coh.get("dominant_echo_bearing_deg") is not None
                    else ""
                )
            )
        return "\n".join(lines)


def _simulate_hydrophone_part(
    cfg: dict,
    ranges_span: tuple[float, float],
    bins: int,
    pings: int,
    backend,
    *,
    reverberation: list,
    noise_level_db: float | None,
) -> np.ndarray:
    from .sim import run_scenario

    c = copy.deepcopy(cfg)
    c["scene"] = []
    c["sources"] = []
    c["reverberation"] = reverberation
    c["pings"] = dict(c.get("pings", {}), count=int(pings), transmit=True)
    rx = dict(c.get("receiver") or {})
    rx.pop("ambient_noise", None)
    rx["noise_rms"] = 0.0
    rx["adc"] = False
    if noise_level_db is not None:
        rx["ambient_noise"] = {"level_db": float(noise_level_db)}
    c["receiver"] = rx
    records = run_scenario(c, backend=backend).records
    return observe_hydrophone_records(
        records,
        ranges=np.array(ranges_span, dtype=np.float64),
        bins=bins,
        blanking_m=ranges_span[0],
        backend=backend,
    ).profile


def _set_scenario_sound_speed(cfg: dict, c_val: float) -> dict:
    """Return a copy of expanded scenario `cfg` with `sound_speed_m_s` updated cleanly."""
    from . import environment as site
    from .sonar import SonarModel

    out = copy.deepcopy(cfg)
    env_in = dict(out.get("environment") or {})
    for derived_key in ("_resolved", "defaulted", "sound_speed", "site_water_depth", "water_depth", "temperature", "salinity", "wind_speed"):
        env_in.pop(derived_key, None)
    env_in["sound_speed_m_s"] = float(c_val)
    ovr = dict(env_in.get("overrides") or {})
    ovr["sound_speed_m_s"] = "fitted by calibrate_hydrophones"
    env_in["overrides"] = ovr
    for derived_key in ("_environment_filled", "_environment_unused", "_environment_stated"):
        out.pop(derived_key, None)
    sonar = SonarModel.load(out["sonar"], out.get("sonar_overrides"))
    env_res = site.resolve(env_in, strict=False)
    out = site.apply_to_scenario(out, env_res, sonar)
    out["environment"] = env_res
    return out


def calibrate_hydrophones(
    records_or_obs,
    scenario,
    *,
    sidecar: str | Path | dict | None = None,
    channels=None,
    rx_positions=None,
    sonar_overrides: dict | None = None,
    levels: str = "absolute",
    anchor: str = "noise",
    reference_noise_level_db: float = 50.0,
    pings: int = 4,
    bins: int = 80,
    ranges=None,
    max_pings: int = 20,
    water_depth_m: float | None = None,
    fit_sound_speed: bool = False,
    sound_speed_grid=None,
    backend=core.Backend.Host,
) -> HydrophoneCalibrationResult:
    """Calibrate scenario boundary strengths (`reverberation[*].offset_db`) and ambient noise
    (`receiver.ambient_noise.level_db`) to a sparse `1..N` hydrophone active log without
    spatial beamforming.

    `records_or_obs`: a list of `PingRecord`s, a path to an `.h5` container or `.wav` (with
    `sidecar`), or a precomputed `HydrophoneObservation`.
    """
    init_over = {"environment": {"water_depth_m": float(water_depth_m)}} if water_depth_m is not None else None
    if isinstance(scenario, (str, Path)):
        base_cfg = load_scenario_config(scenario, init_over)
    else:
        base_cfg = copy.deepcopy(scenario)
        if water_depth_m is not None:
            from . import environment as site
            from .sonar import SonarModel

            env_raw = dict(base_cfg.get("environment") or {})
            for k in ("_resolved", "defaulted", "sound_speed", "site_water_depth", "water_depth"):
                env_raw.pop(k, None)
            env_raw["water_depth_m"] = float(water_depth_m)
            # Clear stale boundary_z so apply_to_scenario updates bottom boundary to new water_depth_m.
            if base_cfg.get("propagation") and "bottom_z" in base_cfg["propagation"]:
                base_cfg["propagation"] = {k: v for k, v in base_cfg["propagation"].items() if k != "bottom_z"}
            if base_cfg.get("reverberation"):
                new_rev = []
                for it in base_cfg["reverberation"]:
                    it_c = dict(it)
                    if it_c.get("model", "lambert") not in site.SURFACE_REVERB_MODELS and float(it_c.get("boundary_z", 1.0)) > 0.0:
                        it_c.pop("boundary_z", None)
                    new_rev.append(it_c)
                base_cfg["reverberation"] = new_rev
            sonar_tmp = SonarModel.load(base_cfg["sonar"], base_cfg.get("sonar_overrides"))
            env_res = site.resolve(env_raw, strict=False)
            base_cfg = site.apply_to_scenario(base_cfg, env_res, sonar_tmp)
            base_cfg["environment"] = env_res

    records = None
    rec_meta: dict = {}
    if isinstance(records_or_obs, HydrophoneObservation):
        obs = records_or_obs
    elif isinstance(records_or_obs, (str, Path)):
        records, rec_meta = load_hydrophone_records(records_or_obs, sidecar=sidecar, channels=channels, max_pings=max_pings)
        obs = None
    else:
        records = list(records_or_obs)
        ch_list = _parse_channels(channels)
        if ch_list is not None and len(ch_list) < records[0].samples.array.shape[0] and max(ch_list) < records[0].samples.array.shape[0]:
            records = [_slice_record_channels(r, ch_list) for r in records]
            rec_meta["sliced_from_file_channels"] = ch_list
        elif ch_list is not None:
            rec_meta["sonar_channel_indices"] = ch_list
        obs = None

    cfg, slice_info = _match_scenario_to_hydrophones(
        base_cfg,
        records=records,
        rx_positions=rx_positions,
        channels=channels,
        recording_meta=rec_meta,
        extra_sonar_overrides=sonar_overrides,
    )

    if obs is None:
        obs = observe_hydrophone_records(records, ranges=ranges, bins=bins, levels=levels, backend=backend)

    multipath_diag = estimate_hydrophone_multipath_geometry(records, cfg, backend=backend) if records else None
    c_init = float((cfg.get("environment") or {}).get("sound_speed", NOMINAL_SOUND_SPEED))
    coherence_diag = compute_pairwise_coherence(records, sound_speed=c_init) if records else None

    bins_n = len(obs.ranges)
    half_step = 0.5 * (obs.ranges[-1] - obs.ranges[0]) / max(bins_n - 1, 1) if bins_n > 1 else 0.5
    r_span = (max(0.1, float(obs.ranges[0] - half_step)), float(obs.ranges[-1] + half_step))

    obs_vec = np.asarray(obs.profile, dtype=np.float64)
    obs_db_raw = 10.0 * np.log10(np.maximum(obs_vec, 1.0e-300))
    # Reject narrow discrete-target echo spikes (>5.5 dB above 7-bin median) so omnidirectional targets do not bias NNLS.
    k_spk = min(7, len(obs_db_raw) if len(obs_db_raw) % 2 == 1 else max(1, len(obs_db_raw) - 1))
    bg_med_db = median_filter(obs_db_raw, size=max(1, k_spk), mode="nearest")
    spike_mask = (obs_db_raw - bg_med_db) > 5.5
    fit_ok = (obs_vec > 0.0) & (~spike_mask)
    if int(fit_ok.sum()) < max(4, int(0.6 * len(obs_vec))):
        fit_ok = obs_vec > 0.0
    n_outliers = int(((obs_vec > 0.0) & (~fit_ok)).sum())

    def _eval_for_cfg(trial_cfg: dict) -> tuple[dict, np.ndarray, float]:
        items_t = list(trial_cfg.get("reverberation") or [])
        parts_t: dict[str, np.ndarray] = {}
        for idx_b, it_b in enumerate(items_t):
            parts_t[f"boundary:{idx_b}"] = _simulate_hydrophone_part(
                trial_cfg, r_span, bins_n, pings, backend, reverberation=[it_b], noise_level_db=None
            )
        parts_t["noise"] = _simulate_hydrophone_part(
            trial_cfg, r_span, bins_n, pings, backend, reverberation=[], noise_level_db=reference_noise_level_db
        )
        names_t = list(parts_t)
        a_mat = np.stack([parts_t[nm][fit_ok] / obs_vec[fit_ok] for nm in names_t], axis=1)
        coef_t, _ = nnls(a_mat, np.ones(int(fit_ok.sum())))
        fit_t = sum(cf * parts_t[nm] for cf, nm in zip(coef_t, names_t))
        rms_t = float(np.sqrt(np.mean((10.0 * np.log10(np.maximum(fit_t[fit_ok], 1.0e-300) / obs_vec[fit_ok])) ** 2)))
        return parts_t, coef_t, rms_t

    fitted_c = None
    if fit_sound_speed:
        grid = (
            [float(v) for v in sound_speed_grid]
            if sound_speed_grid is not None
            else [c_init + dc for dc in (-25.0, -12.0, 0.0, 12.0, 25.0) if 1400.0 <= c_init + dc <= 1600.0]
        )
        best_score = np.inf
        best_pack = None
        best_cfg = cfg
        for c_cand in grid:
            t_cfg = _set_scenario_sound_speed(cfg, c_cand)
            # Re-observe real records if sound speed maps time -> range differently.
            if records is not None:
                recs_c = [r.copy() for r in records]
                for rc in recs_c:
                    ev = rc.environment
                    ev.sound_speed = float(c_cand)
                    rc.environment = ev
                obs_c = observe_hydrophone_records(recs_c, ranges=ranges, bins=bins, levels=levels, backend=backend)
                obs_vec[:] = obs_c.profile
                obs = obs_c
                half_s = 0.5 * (obs.ranges[-1] - obs.ranges[0]) / max(len(obs.ranges) - 1, 1) if len(obs.ranges) > 1 else 0.5
                r_span = (max(0.1, float(obs.ranges[0] - half_s)), float(obs.ranges[-1] + half_s))
            p_t, cf_t, rms_t = _eval_for_cfg(t_cfg)
            coh_pen = 0.0
            if records is not None and slice_info["n_channels_real"] >= 2:
                coh_c = compute_pairwise_coherence(records, sound_speed=c_cand)
                if coh_c["isotropic_rms_residual"] is not None:
                    coh_pen = 2.0 * float(coh_c["isotropic_rms_residual"])
            if rms_t + coh_pen < best_score:
                best_score = rms_t + coh_pen
                best_pack = (p_t, cf_t, rms_t)
                best_cfg = t_cfg
                fitted_c = float(c_cand)
        cfg = best_cfg
        parts, coef, rms = best_pack
        if records is not None and fitted_c is not None:
            coherence_diag = compute_pairwise_coherence(records, sound_speed=fitted_c)
    else:
        parts, coef, rms = _eval_for_cfg(cfg)

    items = list(cfg.get("reverberation") or [])
    names = list(parts)
    fitted = sum(cf * parts[nm] for cf, nm in zip(coef, names))
    share = {nm: float(np.max(cf * parts[nm][fit_ok] / np.maximum(fitted[fit_ok], 1.0e-300))) for cf, nm in zip(coef, names)}
    constrained = {nm: share[nm] >= 0.10 for nm in names}
    gains_db = {nm: (10.0 * np.log10(cf) if cf > 0.0 else -np.inf) for cf, nm in zip(coef, names)}

    held = None
    if obs.levels != "absolute":
        held = anchor if constrained.get(anchor, False) else next((nm for nm in names if constrained[nm]), None)
        if held is None:
            raise ValueError("no term of the model reaches a tenth of the observed hydrophone profile")
        hold_at = 0.0
        if held == "noise":
            from .sim.simulator import _noise_spectrum
            from .sonar import SonarModel

            spec = _noise_spectrum((cfg.get("receiver") or {}).get("ambient_noise"))
            if spec is None:
                raise ValueError("anchor 'noise' needs receiver.ambient_noise in the scenario")
            w = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides")).config["transmit"]["waveform"]
            fc = 0.5 * (float(w["f_start"]) + float(w.get("f_stop", w["f_start"])))
            hold_at = float(spec(np.array([fc]))[0]) - reference_noise_level_db
        shift = hold_at - gains_db[held]
        gains_db = {nm: g + shift for nm, g in gains_db.items()}

    boundaries = [
        {
            "boundary_z": float(it["boundary_z"]),
            "model": it.get("model", "lambert"),
            "item": dict(it),
            "offset_db": float(gains_db[f"boundary:{i}"]),
            "share": share[f"boundary:{i}"],
            "constrained": bool(constrained[f"boundary:{i}"]),
        }
        for i, it in enumerate(items)
    ]

    noise_off = float(gains_db["noise"]) if np.isfinite(gains_db["noise"]) else None
    fitted_noise_db = (reference_noise_level_db + noise_off) if (constrained["noise"] and noise_off is not None) else None

    # Build ready-to-use scenario_overrides dict.
    over: dict = {"reverberation": [{k: v for k, v in b["item"].items()} for b in boundaries]}
    for o_item, b in zip(over["reverberation"], boundaries):
        if b["constrained"]:
            o_item["offset_db"] = float(b["item"].get("offset_db", 0.0) + b["offset_db"])
    if constrained["noise"] and fitted_noise_db is not None:
        over["receiver"] = {"ambient_noise": {"level_db": float(fitted_noise_db)}}
    if water_depth_m is not None or fitted_c is not None:
        env_patch: dict = {}
        if water_depth_m is not None:
            env_patch["water_depth_m"] = float(water_depth_m)
        if fitted_c is not None:
            env_patch["sound_speed_m_s"] = float(fitted_c)
            env_patch["overrides"] = {"sound_speed_m_s": "calibrated from hydrophone log"}
        over["environment"] = env_patch
    if slice_info["is_subset"] and cfg.get("sonar_overrides"):
        over["sonar_overrides"] = copy.deepcopy(cfg["sonar_overrides"])

    geo_warn = multipath_diag["geometry_warning"] if multipath_diag else None
    diagnostics = {
        "channel_subset": slice_info,
        "multipath_geometry": multipath_diag,
        "pairwise_coherence": (
            {k: v for k, v in coherence_diag.items() if k != "frequencies_hz" and k != "pairs"}
            | {
                "pairs": [
                    {pk: pv for pk, pv in pr.items() if pk not in ("coherence", "isotropic_expected")}
                    for pr in coherence_diag.get("pairs", [])
                ]
            }
            if coherence_diag
            else None
        ),
        "outlier_bins_excluded": n_outliers,
        "geometry_warning": geo_warn,
    }
    if "array_slice_note" in slice_info:
        diagnostics["array_slice_note"] = slice_info["array_slice_note"]

    with np.errstate(divide="ignore"):
        obs_db = 10.0 * np.log10(np.maximum(obs_vec, 1.0e-300))
        fit_db = 10.0 * np.log10(np.maximum(fitted, 1.0e-300))
        parts_db = {nm: 10.0 * np.log10(np.maximum(cf * parts[nm], 1.0e-300)) for cf, nm in zip(coef, names)}

    return HydrophoneCalibrationResult(
        boundaries=boundaries,
        noise_offset_db=noise_off,
        noise_constrained=bool(constrained["noise"]),
        reference_noise_level_db=float(reference_noise_level_db),
        fitted_noise_level_db=fitted_noise_db,
        fitted_sound_speed_m_s=fitted_c,
        levels=obs.levels,
        anchor=held,
        rms_residual_db=rms,
        n_channels=slice_info["n_channels_real"],
        channels=slice_info["channels"],
        sonar_n_channels=slice_info["n_channels_sonar"],
        scenario_overrides=_to_builtin(over),
        diagnostics=_to_builtin(diagnostics),
        geometry_warning=geo_warn,
        ranges=obs.ranges,
        observed_db=obs_db,
        fitted_db=fit_db,
        parts_db=parts_db,
    )


@dataclass
class HydrophonePassiveCalibrationResult:
    """Result of passive 1..N hydrophone ambient-noise and directional-source calibration."""
    spectral_level_db_1khz: float
    spectral_slope_db_per_decade: float
    level_at_center_freq_db: float
    coherence: str
    spatial_scale_m: float | None
    rms_residual_db: float
    pairwise_coherence_rms: float
    dominant_source_bearing_deg: float | None
    directional_source_detected: bool
    tdoa_consistency_rms_s: float | None
    excess_tonal_or_ship_db: float
    tones: list[dict]
    n_channels: int
    channels: list[int]
    levels: str
    scenario_overrides: dict
    diagnostics: dict
    noise_model_path: str | None = None
    frequencies_hz: np.ndarray = field(repr=False, default=None)
    observed_psd_db: np.ndarray = field(repr=False, default=None)
    ambient_psd_db: np.ndarray = field(repr=False, default=None)
    fitted_psd_db: np.ndarray = field(repr=False, default=None)

    def overrides(self) -> dict:
        return copy.deepcopy(self.scenario_overrides)

    def report(self) -> str:
        lines = [
            f"hydrophones (passive): {self.n_channels} channels ({self.channels}), levels={self.levels}",
            f"ambient noise fit: {self.spectral_level_db_1khz:.1f} dB re 1 uPa^2/Hz at 1 kHz, "
            f"slope {self.spectral_slope_db_per_decade:+.1f} dB/decade "
            f"({self.rms_residual_db:.2f} dB spectral RMS residual)",
            f"coherence model: {self.coherence} (pairwise RMS {self.pairwise_coherence_rms:.3f}"
            + (f", spatial scale {self.spatial_scale_m:.3f} m" if self.spatial_scale_m is not None else "")
            + ")",
        ]
        if self.directional_source_detected and self.dominant_source_bearing_deg is not None:
            lines.append(
                f"directional source detected: bearing {self.dominant_source_bearing_deg:+.1f} deg "
                f"(TDOA consistency {self.tdoa_consistency_rms_s * 1e6:.1f} us RMS, "
                f"excess broadband/tonal level {self.excess_tonal_or_ship_db:+.1f} dB)"
            )
        else:
            lines.append("directional source: none dominating above ambient background")
        if self.tones:
            lines.append(f"narrowband tones detected: {len(self.tones)}")
        return "\n".join(lines)


def calibrate_passive_hydrophones(
    recording_or_path,
    scenario=None,
    *,
    sidecar: str | Path | dict | None = None,
    channels=None,
    sample_rate: float | None = None,
    rx_positions=None,
    sound_speed: float | None = None,
    sensitivity_db: float | None = None,
    gain_db: float | None = None,
    boresight=None,
    levels: str | None = None,
    nfft: int = 1024,
    f_band: tuple[float, float] | None = None,
    assumed_source_range_m: float = 1000.0,
    noise_model_path: str | Path | None = None,
) -> HydrophonePassiveCalibrationResult:
    """Calibrate `ambient_noise` (`spectral_level_db_1khz`, `spectral_slope_db_per_decade`,
    `coherence`, `spatial_scale_m`) and detect/localize any directional radiator (e.g. a
    passing vessel via `GCC-PHAT` across all M(M-1)/2 baselines) on 1..N passive hydrophones.

    Wraps `gpusonar.sim.noise_fit.fit` and projects the Welch cross-spectral matrix orthogonal
    to any detected Rank-1 plane-wave radiator (`P_perp = I - v v^H / M`) so ambient noise
    estimates remain unbiased in the presence of ship cavitation noise.
    """
    from scipy.io import wavfile

    from .sim import noise as noise_models
    from .sim import noise_fit as nf
    from .sonar import SonarModel

    cfg = None
    sonar = None
    if scenario is not None:
        cfg = load_scenario_config(scenario) if isinstance(scenario, (str, Path)) else copy.deepcopy(scenario)
        if cfg.get("sonar") is not None:
            sonar = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))

    ch_list = _parse_channels(channels)
    sc_meta: dict = {}
    sc_positions = None
    sc_scale = 1.0
    sc_boresight = None
    sc_sound_speed = None

    if sidecar is not None:
        if isinstance(sidecar, dict):
            raw_sc = copy.deepcopy(sidecar)
            sc_dir = os.getcwd()
        else:
            sc_path = os.path.abspath(str(sidecar))
            sc_dir = os.path.dirname(sc_path)
            with open(sc_path, "r", encoding="utf-8") as f:
                raw_sc = yaml.load(f, Loader=_Loader)  # noqa: S506
        norm_sc, sc_meta = _normalise_sidecar_dict(raw_sc, sidecar_dir=sc_dir)
        sc_scale = float(norm_sc.get("scale", 1.0))
        if "boresight" in norm_sc:
            sc_boresight = np.asarray(norm_sc["boresight"], dtype=np.float64)
        if "environment" in norm_sc and isinstance(norm_sc["environment"], dict) and "sound_speed" in norm_sc["environment"]:
            sc_sound_speed = float(norm_sc["environment"]["sound_speed"])
        el = norm_sc.get("elements")
        if isinstance(el, dict) and "pitch" in el:
            cnt = int(el["count"])
            ax = np.asarray(el.get("axis", [1.0, 0.0, 0.0]), dtype=np.float64)
            ax /= np.linalg.norm(ax)
            orig = np.asarray(el.get("origin", [0.0, 0.0, 0.0]), dtype=np.float64)
            sc_positions = orig + (np.arange(cnt) - 0.5 * (cnt - 1))[:, None] * float(el["pitch"]) * ax
        elif isinstance(el, list):
            sc_positions = np.asarray(el, dtype=np.float64)

    # Load or construct `noise_fit.Recording`.
    if isinstance(recording_or_path, nf.Recording):
        rec = recording_or_path
    elif isinstance(recording_or_path, (str, Path)):
        p_str = str(recording_or_path)
        ext = os.path.splitext(p_str)[1].lower()
        if ext == ".wav" and sidecar is not None:
            rate_w, raw_w = wavfile.read(p_str)
            if raw_w.ndim == 1:
                raw_w = raw_w[:, None]
            if raw_w.dtype == np.int16:
                arr_w = (raw_w.astype(np.float64) / 32768.0).T * sc_scale
            elif raw_w.dtype == np.int32:
                arr_w = (raw_w.astype(np.float64) / 2147483648.0).T * sc_scale
            elif raw_w.dtype == np.uint8:
                arr_w = ((raw_w.astype(np.float64) - 128.0) / 128.0).T * sc_scale
            else:
                arr_w = raw_w.astype(np.float64).T * sc_scale
            n_tot_ch = arr_w.shape[0]
            keep = ch_list if (ch_list is not None and max(ch_list) < n_tot_ch and len(ch_list) < n_tot_ch) else list(range(n_tot_ch))
            arr_w = arr_w[keep]
            pos_use = sc_positions[keep] if (sc_positions is not None and len(sc_positions) == n_tot_ch) else sc_positions
            rec = nf.Recording(segments=[arr_w], sample_rate=float(rate_w), positions=pos_use, channels=keep, source=os.path.basename(p_str))
        else:
            rec = nf.load_recording(p_str, channels=ch_list)
    elif isinstance(recording_or_path, (list, tuple)) and len(recording_or_path) > 0 and hasattr(recording_or_path[0], "samples"):
        recs_in = list(recording_or_path)
        if ch_list is not None and len(ch_list) < recs_in[0].samples.array.shape[0] and max(ch_list) < recs_in[0].samples.array.shape[0]:
            recs_in = [_slice_record_channels(r, ch_list) for r in recs_in]
        r0 = recs_in[0]
        segs = [np.asarray(r.samples.array, dtype=np.complex128 if r.samples.is_complex() else np.float64) for r in recs_in]
        pos_r = np.array([list(e.lever_arm) for e in r0.geometry.rx], dtype=np.float64)
        rec = nf.Recording(
            segments=segs,
            sample_rate=float(r0.samples.sample_rate),
            center_frequency=float(r0.samples.center_frequency) if r0.samples.is_complex() else 0.0,
            positions=pos_r,
            channels=list(range(segs[0].shape[0])),
        )
        if boresight is None and len(r0.geometry.rx) > 0:
            sc_boresight = np.asarray(r0.geometry.rx[0].boresight, dtype=np.float64)
        if sc_sound_speed is None:
            sc_sound_speed = float(r0.environment.sound_speed)
    else:
        arr_in = np.atleast_2d(np.asarray(recording_or_path))
        if sample_rate is None:
            raise ValueError("calibrate_passive_hydrophones: give sample_rate when passing a raw array")
        if ch_list is not None and max(ch_list) < arr_in.shape[0] and len(ch_list) < arr_in.shape[0]:
            arr_in = arr_in[ch_list]
        rec = nf.Recording(segments=[arr_in], sample_rate=float(sample_rate), positions=rx_positions, channels=list(range(arr_in.shape[0])))

    m_real = rec.n_channels
    c_eff = float(
        sound_speed
        or sc_sound_speed
        or ((cfg.get("environment") or {}).get("sound_speed") if cfg else None)
        or (sonar.nominal_sound_speed if sonar else NOMINAL_SOUND_SPEED)
    )

    if rx_positions is not None:
        pos_eff = np.asarray(rx_positions, dtype=np.float64)
    elif rec.positions is not None and len(rec.positions) == m_real:
        pos_eff = np.asarray(rec.positions, dtype=np.float64)
    elif sonar is not None:
        idx_s = ch_list if (ch_list is not None and len(ch_list) == m_real and max(ch_list) < sonar.n_elements) else list(range(min(m_real, sonar.n_elements)))
        pos_eff = np.asarray(sonar.positions[idx_s], dtype=np.float64) if len(idx_s) == m_real else None
    else:
        pos_eff = None
    rec.positions = pos_eff

    bore_eff = (
        np.asarray(boresight, dtype=np.float64)
        if boresight is not None
        else (sc_boresight if sc_boresight is not None else (sonar.boresight if sonar is not None else np.array([0.0, 1.0, 0.0])))
    )

    # Sensitivity + gain conversion from sample units to uPa.
    sens_val = sensitivity_db if sensitivity_db is not None else sc_meta.get("sensitivity_db")
    gain_val = gain_db if gain_db is not None else sc_meta.get("gain_db")
    if sens_val is None and sonar is not None:
        sens_val = sonar.config["receive"].get("sensitivity_db")
    if gain_val is None and sonar is not None:
        gain_val = sonar.config["receive"].get("gain_db", 0.0)

    if levels is None:
        levels_eff = "absolute" if sens_val is not None else "relative"
    else:
        levels_eff = str(levels)
    sens_total_db = (float(sens_val) + float(gain_val or 0.0)) if (levels_eff == "absolute" and sens_val is not None) else 0.0

    min_seg_len = min(int(s.shape[1]) for s in rec.segments)
    nfft_eff = min(int(nfft), max(64, 1 << int(np.floor(np.log2(max(min_seg_len // 4, 64))))))
    model = nf.fit(rec, nfft=nfft_eff, positions=pos_eff, sound_speed=c_eff)
    if noise_model_path is not None:
        model.save(str(noise_model_path))

    # Broadband GCC-PHAT directional radiator detection across all M(M-1)/2 baselines.
    if pos_eff is not None and m_real >= 2:
        tdoa = _solve_gcc_phat_tdoa(
            rec.segments,
            rec.sample_rate,
            pos_eff,
            c_eff,
            center_frequency=rec.center_frequency,
            boresight=bore_eff,
            f_band=f_band,
        )
    else:
        tdoa = {
            "n_baselines": 0,
            "directional_detected": False,
            "dominant_bearing_deg": None,
            "unit_arrival_vector": None,
            "tdoa_consistency_rms_s": None,
            "mean_peak_snr": 0.0,
            "baselines": [],
            "port_starboard_ambiguous": True,
        }

    # Extract one-sided (real) or passband (complex baseband) frequency grid and CSD matrix.
    if model.is_complex:
        order = np.argsort(model.frequency)
        f_all = model.frequency[order] + model.center_frequency
        # Baseband CSD carries 2x the one-sided real PSD (`sim/noise.py:130`), so divide by 2.
        s_one_sided = 0.5 * model.csd[order]
    else:
        half = model.nfft // 2
        f_all = model.frequency[1:half]
        s_one_sided = 2.0 * model.csd[1:half]

    if f_band is not None:
        f_mask = (f_all >= float(f_band[0])) & (f_all <= float(f_band[1]))
    elif model.is_complex:
        f_mask = (f_all > 10.0) & (np.abs(f_all - model.center_frequency) <= 0.42 * model.sample_rate)
    else:
        f_mask = (f_all >= max(50.0, 0.03 * 0.5 * model.sample_rate)) & (f_all <= 0.85 * 0.5 * model.sample_rate)
    if int(f_mask.sum()) < 4:
        f_mask = f_all > 0.0

    f_fit = f_all[f_mask]
    s_fit = s_one_sided[f_mask]
    total_psd = np.real(np.einsum("fcc->fc", s_fit)).mean(axis=1)

    # Separate Rank-1 directional radiator power from ambient ocean noise using orthogonal projection P_perp(f).
    if tdoa["directional_detected"] and pos_eff is not None and m_real >= 2:
        u_vec = np.asarray(tdoa["unit_arrival_vector"], dtype=np.float64)
        tau_el = (pos_eff @ u_vec) / c_eff
        amb_psd = np.zeros_like(total_psd)
        eye_m = np.eye(m_real, dtype=np.complex128)
        for k_f, fk in enumerate(f_fit):
            v_steer = np.exp(1j * 2.0 * np.pi * float(fk) * tau_el)
            p_perp = eye_m - np.outer(v_steer, np.conj(v_steer)) / float(m_real)
            gamma_iso = noise_models.isotropic_coherence(pos_eff, float(fk), c_eff)
            num = float(np.real(np.trace(p_perp @ s_fit[k_f])))
            den = max(float(np.real(np.trace(p_perp @ gamma_iso))), 0.15 * (m_real - 1))
            amb_psd[k_f] = np.clip(num / den, 1.0e-300, total_psd[k_f])
    else:
        amb_psd = total_psd.copy()

    obs_psd_db = 10.0 * np.log10(np.maximum(total_psd, 1.0e-300)) - sens_total_db
    amb_psd_db = 10.0 * np.log10(np.maximum(amb_psd, 1.0e-300)) - sens_total_db

    # Log-frequency linear regression: L(f) = L_1kHz + slope_db_per_decade * log10(f / 1000 Hz).
    x_log = np.log10(np.maximum(f_fit, 1.0) / 1000.0)
    if float(np.ptp(x_log)) > 1.0e-3:
        slope_dec, level_1k = np.polyfit(x_log, amb_psd_db, 1)
    else:
        slope_dec, level_1k = 0.0, float(np.mean(amb_psd_db))
    fitted_psd_db = float(level_1k) + float(slope_dec) * x_log
    spec_rms_db = float(np.sqrt(np.mean((amb_psd_db - fitted_psd_db) ** 2)))

    fc_ref = float(sonar.center_frequency) if sonar is not None else float(np.sqrt(f_fit[0] * f_fit[-1]))
    level_fc_db = float(level_1k) + float(slope_dec) * float(np.log10(max(fc_ref, 1.0) / 1000.0))

    # Coherence model selection (`isotropic`, `surface`, `independent`) and pairwise RMS.
    best_coh_name = "isotropic"
    best_coh_rms = 0.0
    spatial_scale_m = None
    if pos_eff is not None and m_real >= 2:
        iu = np.triu_indices(m_real, 1)
        # If directional source was present, project orthogonal via PSD congruence so matrix stays Hermitian PSD.
        s_amb_mat = s_fit.copy()
        if tdoa["directional_detected"]:
            u_vec = np.asarray(tdoa["unit_arrival_vector"], dtype=np.float64)
            tau_el = (pos_eff @ u_vec) / c_eff
            eye_m = np.eye(m_real, dtype=np.complex128)
            for k_f, fk in enumerate(f_fit):
                v_steer = np.exp(1j * 2.0 * np.pi * float(fk) * tau_el)
                p_ship = np.outer(v_steer, np.conj(v_steer)) / float(m_real)
                p_perp = eye_m - p_ship
                s_amb_mat[k_f] = p_perp @ s_fit[k_f] @ p_perp + float(amb_psd[k_f]) * p_ship
        d_amb = np.sqrt(np.maximum(np.real(np.einsum("fcc->fc", s_amb_mat)), 1.0e-300))
        gamma_emp = s_amb_mat / (d_amb[:, :, None] * d_amb[:, None, :])

        # Sample up to 24 frequencies across band for model comparison.
        idx_sub = np.linspace(0, len(f_fit) - 1, min(24, len(f_fit))).astype(int)
        cand_rms = {}
        for cname in ("isotropic", "surface", "independent"):
            errs = []
            for ii in idx_sub:
                fk = float(f_fit[ii])
                g_mod = (
                    np.eye(m_real, dtype=np.complex128)
                    if cname == "independent"
                    else noise_models.coherence_matrix(cname, pos_eff, fk, c_eff)
                )
                errs.append(np.abs(gamma_emp[ii][iu] - g_mod[iu]) ** 2)
            cand_rms[cname] = float(np.sqrt(np.mean(np.concatenate(errs))))
        best_coh_name = min(cand_rms, key=cand_rms.get)
        best_coh_rms = cand_rms[best_coh_name]

        # Spatial coherence scale at mid-band frequency (0.302 * lambda for isotropic if beyond aperture).
        coh_rows = model.report.get("coherence_length") or []
        finite_scales = [float(r["length"]) for r in coh_rows if r.get("unit") == "m" and np.isfinite(r["length"])]
        f_mid = float(np.median(f_fit))
        spatial_scale_m = float(np.median(finite_scales)) if finite_scales else float(0.302 * c_eff / max(f_mid, 1.0))

    # Excess broadband/tonal received power above ambient background.
    df = float(f_fit[1] - f_fit[0]) if len(f_fit) > 1 else float(rec.sample_rate / model.nfft)
    p_amb_band = float(np.sum(amb_psd) * df)
    p_tot_band = float(np.sum(total_psd) * df)
    p_tones = float(sum(float(np.mean(np.abs(t["amplitude"]) ** 2)) for t in model.tones))
    excess_db = float(10.0 * np.log10(max(p_tot_band + p_tones, 1.0e-300) / max(p_amb_band, 1.0e-300)))

    tones_summary = [
        {
            "frequency_hz": float(t["frequency"]),
            "level_above_background_db": float(t["level_above_background_db"]),
        }
        for t in model.tones
    ]

    # Build scenario_overrides and optional D-305 `ship_signature` source suggestion.
    over: dict = {}
    if noise_model_path is not None:
        over["receiver"] = {
            "ambient_noise": {
                "model": "fitted",
                "file": str(noise_model_path),
            }
        }
    else:
        over["receiver"] = {
            "ambient_noise": {
                "level_db": float(level_fc_db),
                "coherence": best_coh_name,
            }
        }

    slice_info = None
    if cfg is not None:
        adapted_cfg, slice_info = _match_scenario_to_hydrophones(
            cfg,
            rx_positions=pos_eff,
            channels=channels,
            recording_meta=sc_meta,
        )
        if slice_info["is_subset"] and adapted_cfg.get("sonar_overrides"):
            over["sonar_overrides"] = copy.deepcopy(adapted_cfg["sonar_overrides"])

    suggested_ship = None
    if tdoa["directional_detected"] and tdoa["dominant_bearing_deg"] is not None:
        u_arr = np.asarray(tdoa["unit_arrival_vector"], dtype=np.float64)
        plat_pos = np.asarray(((cfg or {}).get("platform") or {}).get("position", [0.0, 0.0, 20.0]), dtype=np.float64)
        src_pos = plat_pos + float(assumed_source_range_m) * u_arr
        src_pos[2] = min(max(float(src_pos[2]), 2.0), 8.0)  # surface vessel draft depth
        ship_band_psd = np.maximum(total_psd - amb_psd, 1.0e-300)
        rx_ship_db = float(10.0 * np.log10(np.mean(ship_band_psd)) - sens_total_db)
        est_sl_db = rx_ship_db + 20.0 * float(np.log10(max(float(assumed_source_range_m), 1.0)))
        # Wales-Heitmeyer nominal 12-kt, 100-m ship level at f_mid:
        f_mid = max(float(np.median(f_fit)), 100.0)
        wh_ref_db = (
            230.0
            - 10.0 * float(np.log10(f_mid**3.594))
            + 10.0 * float(np.log10((1.0 + (f_mid / 340.0) ** 2) ** 0.917))
        )
        level_offset_db = float(est_sl_db - wh_ref_db)
        suggested_ship = {
            "label": "calibrated_vessel",
            "origin": [round(float(v), 2) for v in src_pos],
            "velocity": [0.0, 0.0, 0.0],
            "signal": {
                "type": "ship_signature",
                "speed_kts": 12.0,
                "length_m": 100.0,
                "level_offset_db": round(level_offset_db, 2),
            },
        }

    used_channels = list(rec.channels) if rec.channels is not None else list(range(m_real))
    diagnostics = {
        "ambient_noise_parametric": {
            "spectral_level_db_1khz": float(level_1k),
            "spectral_slope_db_per_decade": float(slope_dec),
            "level_at_center_freq_db": float(level_fc_db),
            "coherence": best_coh_name,
            "spatial_scale_m": spatial_scale_m,
        },
        "tdoa": tdoa,
        "suggested_ship_source": suggested_ship,
        "tail": model.report.get("tail"),
        "channel_subset": slice_info,
    }

    return HydrophonePassiveCalibrationResult(
        spectral_level_db_1khz=float(level_1k),
        spectral_slope_db_per_decade=float(slope_dec),
        level_at_center_freq_db=float(level_fc_db),
        coherence=best_coh_name,
        spatial_scale_m=spatial_scale_m,
        rms_residual_db=spec_rms_db,
        pairwise_coherence_rms=float(best_coh_rms),
        dominant_source_bearing_deg=tdoa["dominant_bearing_deg"],
        directional_source_detected=bool(tdoa["directional_detected"]),
        tdoa_consistency_rms_s=tdoa["tdoa_consistency_rms_s"],
        excess_tonal_or_ship_db=excess_db,
        tones=tones_summary,
        n_channels=m_real,
        channels=used_channels,
        levels=levels_eff,
        scenario_overrides=_to_builtin(over),
        diagnostics=_to_builtin(diagnostics),
        noise_model_path=str(noise_model_path) if noise_model_path is not None else None,
        frequencies_hz=f_fit,
        observed_psd_db=obs_psd_db,
        ambient_psd_db=amb_psd_db,
        fitted_psd_db=fitted_psd_db,
    )


# --- SAS images ------------------------------------------------------------------------------------

@dataclass
class SasCalibration:
    scintillation_index: float                 # variance of intensity over its mean squared, bare seabed
    cell_area_m2: float                        # correlation area of the speckle: one resolution cell
    scatterers_per_cell: float                 # inf when the speckle is fully developed
    density_per_m2: float                      # scatterers per square metre that give this texture
    shadow_below_seabed_db: float              # how far the darkest regions lie below the bare seabed
    bare_fraction: float                       # fraction of the image judged bare seabed
    blocks: int
    shadow_clipped: bool = False               # the darkest pixels sit at the image's floor: the true depth is at least this

    def overrides(self, seafloor_label: str | None = None, max_density: float = 5000.0) -> dict:
        """What to change in a scenario's `seafloor` item. Developed speckle needs no more than
        a few scatterers per cell; `max_density` caps what is asked of the simulator."""
        return _to_builtin({
            "seafloor": {"label": seafloor_label, "density": float(min(self.density_per_m2, max_density))},
            "shadow_below_seabed_db": float(self.shadow_below_seabed_db),
        })

    def report(self) -> str:
        per_cell = "more than 20 (fully developed)" if self.scatterers_per_cell > 20 else f"{self.scatterers_per_cell:.2g}"
        return "\n".join([
            f"bare seabed: {100 * self.bare_fraction:.0f}% of {self.blocks} blocks",
            f"speckle: scintillation index {self.scintillation_index:.2f} (1.0 is fully developed)",
            f"resolution cell from the speckle's correlation: {self.cell_area_m2 * 1e4:.1f} cm^2",
            f"scatterers per cell: {per_cell}; density {self.density_per_m2:.3g} per m^2",
            f"shadows lie {self.shadow_below_seabed_db:.1f} dB below the bare seabed (noise and sidelobe floor)"
            + (": the image is clipped there, so at least that deep" if self.shadow_clipped else "")])


def scatterers_per_cell(scintillation_index: float) -> float:
    """For a Poisson number of scatterers with complex Gaussian amplitudes in a cell, the
    intensity has scintillation index 1 + 2 / mean count."""
    return float(np.inf) if scintillation_index <= 1.0 else 2.0 / (scintillation_index - 1.0)


def _correlation_area(block: np.ndarray, max_lag: int = 12) -> float:
    """Pixels in one speckle: the half-height widths of the intensity autocorrelation's
    central peak along each axis, as the area of the Gaussian with those widths."""
    b = block - block.mean()
    acf = np.fft.fftshift(np.fft.ifft2(np.abs(np.fft.fft2(b)) ** 2).real)
    acf /= acf.max()
    c = np.array(acf.shape) // 2

    def width(cut):
        k = 1
        while k < max_lag and cut[k] > 0.5:
            k += 1
        # Linear interpolation of the half-height crossing; both sides are the same.
        return 2.0 * (k - 1 + (cut[k - 1] - 0.5) / max(cut[k - 1] - cut[k], 1e-9))

    w0, w1 = width(acf[c[0]:c[0] + max_lag + 1, c[1]]), width(acf[c[0], c[1]:c[1] + max_lag + 1])
    return float(np.pi / (4.0 * np.log(2.0)) * w0 * w1)


def calibrate_sas_image(intensity, pixel_m, *, block: int = 48) -> SasCalibration:
    """Texture statistics of a SAS intensity image (power, linear; any overall gain).

    The image is cut into blocks. Bare seabed is taken to be the blocks whose mean lies
    within 1.5 dB of the median block mean and whose own statistics are typical (objects
    and shadow edges make a block's scintillation index jump). `pixel_m`: one number or
    (along track, across track).
    """
    img = np.asarray(intensity, dtype=float)
    px = (float(pixel_m), float(pixel_m)) if np.isscalar(pixel_m) else tuple(float(v) for v in pixel_m)
    n0, n1 = img.shape[0] // block, img.shape[1] // block
    tiles = img[:n0 * block, :n1 * block].reshape(n0, block, n1, block).swapaxes(1, 2).reshape(-1, block, block)
    tiles = tiles[np.all(tiles > 0, axis=(1, 2)) | (tiles.mean(axis=(1, 2)) > 0)]
    means = tiles.mean(axis=(1, 2))
    valid = means > 0
    tiles, means = tiles[valid], means[valid]
    med = np.median(means)
    level_ok = np.abs(10 * np.log10(means / med)) < 1.5
    si = tiles.var(axis=(1, 2)) / means**2
    si_med = np.median(si[level_ok])
    bare = level_ok & (si < 2.0 * si_med + 0.5)
    si_bare = float(np.median(si[bare]))
    area_px = float(np.median([_correlation_area(t) for t in tiles[bare][:64]]))
    cell = area_px * px[0] * px[1]
    lam = scatterers_per_cell(si_bare)
    # Shadows are smaller than the statistics blocks: look for them in 8 x 8 pixel means.
    m0, m1 = img.shape[0] // 8, img.shape[1] // 8
    small = img[:m0 * 8, :m1 * 8].reshape(m0, 8, m1, 8).mean(axis=(1, 3))
    shadow = float(10 * np.log10(max(np.percentile(small, 1.0), 1e-300) / np.median(means[bare])))
    clipped = bool(np.mean(img <= img.min() * (1.0 + 1e-9)) > 0.01)
    return SasCalibration(si_bare, cell, lam, (lam if np.isfinite(lam) else 20.0) / cell, shadow,
                          float(bare.mean()), int(len(tiles)), clipped)


def load_image(path) -> np.ndarray:
    """An intensity image from .npy (power), or from an 8- or 16-bit picture (PNG, TIFF),
    whose grey level is taken as amplitude. A picture that was log-compressed for display
    has lost its statistics; give the display's dB range to `from_display_db` instead."""
    path = str(path)
    if path.endswith(".npy"):
        return np.load(path).astype(float)
    from PIL import Image
    a = np.asarray(Image.open(path).convert("F"), dtype=float)
    return a**2


def from_display_db(grey: np.ndarray, db_min: float, db_max: float, grey_max: float = 255.0) -> np.ndarray:
    """Undo a linear-in-dB grey scale: grey 0..grey_max maps to db_min..db_max. Returns power.
    Pixels at either end of the scale were clipped and are wrong by an unknown amount."""
    g = np.asarray(grey, dtype=float)
    return 10.0 ** ((db_min + (db_max - db_min) * g / grey_max) / 10.0)


# --- pre-flight checks of a real recording before any fit (CAL-1, sonar-4g8b; tools/validate_real_sidecar.py) --------
#
# Every threshold below is ours (named in docs/tasks/REMOTE_BOX_CALIBRATION_SUITE.md Step 1.2), not a paper's number.
# The diffuse-noise coherence model is the spherically isotropic one, gamma_ij(f) = sin(k d_ij) / (k d_ij)
# = sinc(2 f d_ij / c) (via secondary: the standard result attributed to Cron and Sherman 1962, JASA 34, as
# compute_pairwise_coherence above uses it); a surface-noise field or a directional source makes it only approximate, which is why a channel-order
# finding is reported with both costs, for a person to judge.

PREFLIGHT_CLIP_LEVEL = 0.999          # |sample| >= this x full scale counts as on the rail (ours)
PREFLIGHT_DEAD_DB = 12.0              # channel RMS this far below the array median: dead (ours)
PREFLIGHT_HOT_DB = 20.0               # ... this far above: hot / shorted to something loud (ours)
PREFLIGHT_HUM_DB = 15.0               # a mains line this far above its neighbouring spectrum (ours)
PREFLIGHT_DC_FRACTION = 0.01          # |mean| above this fraction of full scale (ours)


def adc_health(audio, sample_rate: float, ping_times_s, window_s: float, *, full_scale: float = 1.0,
               clip_level: float = PREFLIGHT_CLIP_LEVEL, dead_db: float = PREFLIGHT_DEAD_DB,
               hot_db: float = PREFLIGHT_HOT_DB) -> dict:
    """ADC health of a recording `[channels, samples]` (sample units, `full_scale` at the rail): the fraction of
    samples on the rail inside `[t_tx, t_tx + window_s]` of every ping and over the whole file, the time after each
    transmit at which the last railed sample ends (the overload recovery), DC offset per channel (fraction of full
    scale), and channels whose RMS lies `dead_db` below or `hot_db` above the array median."""
    x = np.atleast_2d(np.asarray(audio, dtype=np.float64))
    n_ch, n = x.shape
    fs = float(sample_rate)
    rail = float(clip_level) * float(full_scale)
    on_rail = np.abs(x) >= rail
    win_n = max(1, int(round(float(window_s) * fs)))
    in_win = 0
    clipped = 0
    recovery = []
    for t in np.asarray(ping_times_s, dtype=float):
        i0 = int(round(t * fs))
        if i0 < 0 or i0 >= n:
            continue
        seg = on_rail[:, i0:min(n, i0 + win_n)]
        in_win += seg.size
        clipped += int(seg.sum())
        any_ch = np.nonzero(seg.any(axis=0))[0]
        recovery.append(float((any_ch[-1] + 1) / fs) if len(any_ch) else 0.0)
    dc = np.mean(x, axis=1) / float(full_scale)
    rms = np.sqrt(np.mean((x - np.mean(x, axis=1, keepdims=True)) ** 2, axis=1))
    rms_db = 20.0 * np.log10(np.maximum(rms, 1.0e-30))
    med = float(np.median(rms_db))
    return {
        "clip_fraction_in_windows": float(clipped / in_win) if in_win else 0.0,
        "clip_fraction_file": float(on_rail.mean()),
        "clipped_channels": [int(k) for k in np.nonzero(on_rail.any(axis=1))[0]],
        "recovery_s": recovery,
        "recovery_s_max": float(max(recovery)) if recovery else 0.0,
        "dc_offset_fraction": [float(v) for v in dc],
        "rms_db_re_full_scale": [float(v - 20.0 * np.log10(float(full_scale))) for v in rms_db],
        "rms_db_below_median": [float(med - v) for v in rms_db],
        "dead_channels": [int(k) for k in range(n_ch) if rms_db[k] < med - float(dead_db)],
        "hot_channels": [int(k) for k in range(n_ch) if rms_db[k] > med + float(hot_db)],
    }


def mains_hum_lines(audio, sample_rate: float, *, mains=(50.0, 60.0), harmonics: int = 3,
                    threshold_db: float = PREFLIGHT_HUM_DB, resolution_hz: float = 2.0) -> list[dict]:
    """Mains lines (and harmonics) standing `threshold_db` above the median of the spectrum around them, in the
    channel-mean power spectrum. Returns [{frequency_hz, excess_db}]."""
    from scipy.signal import welch
    x = np.atleast_2d(np.asarray(audio, dtype=np.float64))
    fs = float(sample_rate)
    nper = int(2 ** np.ceil(np.log2(max(fs / float(resolution_hz), 64.0))))
    nper = min(nper, x.shape[1])
    f, p = welch(x, fs=fs, nperseg=nper, axis=-1)
    p = np.mean(p, axis=0)
    df = float(f[1] - f[0]) if len(f) > 1 else fs
    out = []
    for base in mains:
        for h in range(1, int(harmonics) + 1):
            fh = base * h
            if fh >= 0.5 * fs or fh < 2.0 * df:
                continue
            k = int(round(fh / df))
            lo, hi = max(1, k - 25), min(len(p), k + 26)
            around = np.concatenate([p[lo:max(lo, k - 2)], p[min(hi, k + 3):hi]])
            if len(around) < 5:
                continue
            excess = 10.0 * np.log10(max(float(np.max(p[max(0, k - 1):k + 2])), 1e-300) / max(float(np.median(around)), 1e-300))
            if excess >= float(threshold_db):
                out.append({"frequency_hz": float(fh), "excess_db": float(excess)})
    return out


def noise_coherence_matrix(segments, sample_rate: float, *, nfft: int = 512, f_band=None) -> tuple[np.ndarray, np.ndarray, int]:
    """Welch cross-spectral coherence over a list of `[channels, n]` noise-only segments (each at least `nfft`
    long; shorter ones are skipped). Returns `(f [F], gamma [F, M, M] complex, blocks averaged)`."""
    fs = float(sample_rate)
    win = np.hanning(nfft + 1)[:nfft]
    hop = nfft // 2
    s = None
    blocks = 0
    for seg in segments:
        x = np.atleast_2d(np.asarray(seg, dtype=np.float64))
        if x.shape[1] < nfft:
            continue
        x = x - np.mean(x, axis=1, keepdims=True)
        for s0 in range(0, x.shape[1] - nfft + 1, hop):
            xf = np.fft.rfft(x[:, s0:s0 + nfft] * win, axis=1)
            c = np.einsum("af,bf->fab", xf, np.conj(xf))
            s = c if s is None else s + c
            blocks += 1
    if s is None:
        raise ValueError(f"no noise segment of at least {nfft} samples")
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    keep = f > 0.0
    if f_band is not None:
        keep &= (f >= float(f_band[0])) & (f <= float(f_band[1]))
    f, s = f[keep], s[keep] / blocks
    d = np.sqrt(np.maximum(np.real(np.einsum("fcc->fc", s)), 1e-300))
    return f, s / (d[:, :, None] * d[:, None, :]), blocks


def _coherence_cost(re_gamma, f, dist, c) -> float:
    return float(np.mean((re_gamma - np.sinc(2.0 * f * dist / c)) ** 2))


def audit_channel_order(f, gamma, positions, sound_speed: float, *, exclude=(), tie_fraction: float = 0.05,
                        min_gain: float = 0.01, c_search=(1350.0, 1650.0), c_step: float = 0.5,
                        max_brute_channels: int = 8) -> dict:
    """Which element each recorded channel is wired to, from diffuse-noise coherence: the map of the live channels
    (all but `exclude`, e.g. dead ones) onto the stated elements whose element-pair spacings best explain Re gamma_ij(f)
    as sinc(2 f d / c) (mean squared misfit over pairs and frequencies). Exhaustive up to `max_brute_channels` live
    channels (all injective maps), else pairwise swaps from the stated order. Among maps within `tie_fraction` of the
    best (a uniform line read backwards fits as well as forwards), the one moving fewest channels is taken. A
    re-wiring is reported (`permuted`) only when the stated order's misfit is twice the chosen map's and `min_gain`
    worse in absolute terms. Then the sound speed is fitted on the chosen map (`sound_speed_coherence`)."""
    import itertools
    pos = np.asarray(positions, dtype=np.float64)
    m = pos.shape[0]
    live = [k for k in range(m) if k not in set(int(e) for e in exclude)]
    f = np.asarray(f, dtype=float)
    re_g = np.real(np.asarray(gamma))
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    pairs = [(p, q) for p in range(len(live)) for q in range(p + 1, len(live))]
    out = {"live_channels": live, "excluded_channels": sorted(set(range(m)) - set(live)), "n_frequencies": int(len(f)),
           "frequency_band_hz": [float(f[0]), float(f[-1])] if len(f) else None}
    if len(pairs) == 0:
        out.update(permuted=False, suspected_map=None, stated_cost=None, best_cost=None, sound_speed_coherence=None)
        return out
    c = float(sound_speed)
    model = np.sinc(2.0 * f[None, None, :] * dist[:, :, None] / c)               # [M, M, F]
    # misfit of measured pair (live p, live q) explained by element pair (a, b): [P, M, M]
    cost_pair = np.stack([np.mean((re_g[None, None, :, live[p], live[q]] - model) ** 2, axis=-1) for p, q in pairs])
    pi = np.array([p for p, _ in pairs])
    qi = np.array([q for _, q in pairs])
    ident = np.array(live)

    def cost_of(maps):                                                            # maps [K, L] element of each live channel
        return cost_pair[np.arange(len(pairs))[None, :], maps[:, pi], maps[:, qi]].mean(axis=1)

    stated = float(cost_of(ident[None, :])[0])
    if len(live) <= int(max_brute_channels) and m <= 10:
        maps = np.array(list(itertools.permutations(range(m), len(live))), dtype=np.int64)
        costs = cost_of(maps)
    else:
        cur, cur_cost = ident.copy(), stated
        improved = True
        while improved:
            improved = False
            for a in range(len(live)):
                for b in range(a + 1, len(live)):
                    trial = cur.copy()
                    trial[a], trial[b] = trial[b], trial[a]
                    tc = float(cost_of(trial[None, :])[0])
                    if tc < cur_cost - 1e-12:
                        cur, cur_cost, improved = trial, tc, True
        maps = np.stack([ident, cur])
        costs = np.array([stated, cur_cost])
    best = float(costs.min())
    near = np.nonzero(costs <= best + max(float(tie_fraction) * best, 1e-12))[0]
    moved = (maps[near] != ident[None, :]).sum(axis=1)
    pick = near[np.lexsort((costs[near], moved))[0]]
    chosen, chosen_cost = maps[pick], float(costs[pick])
    permuted = bool(np.any(chosen != ident) and stated > 2.0 * chosen_cost and stated - chosen_cost > float(min_gain))
    use = chosen if permuted else ident
    grid = np.arange(float(c_search[0]), float(c_search[1]) + 0.5 * c_step, float(c_step))
    d_used = np.array([dist[use[p], use[q]] for p, q in pairs])                   # [P]
    g_used = np.stack([re_g[:, live[p], live[q]] for p, q in pairs])               # [P, F]
    c_cost = np.array([np.mean((g_used - np.sinc(2.0 * f[None, :] * d_used[:, None] / cc)) ** 2) for cc in grid])
    c_hat = float(grid[int(np.argmin(c_cost))])
    swaps = []
    if permuted:
        for k, ch in enumerate(live):
            if int(chosen[k]) != ch:
                swaps.append({"channel": int(ch), "element": int(chosen[k])})
    out.update(
        permuted=permuted,
        suspected_map={int(ch): int(chosen[k]) for k, ch in enumerate(live)} if permuted else None,
        moved_channels=swaps,
        stated_cost=stated,
        best_cost=chosen_cost,
        sound_speed_coherence=c_hat,
        sound_speed_cost=float(c_cost.min()),
        pairs=[{"pair": [int(live[p]), int(live[q])], "spacing_m": float(dist[live[p], live[q]]),
                "residual_rms": float(np.sqrt(cost_pair[k, live[p], live[q]]))} for k, (p, q) in enumerate(pairs)],
    )
    return out


_SIMCAL_ARRAY_EXPORTS = {
    "FlankBeamspaceCalibrationResult",
    "PassiveArrayBtrCalibrationResult",
    "calibrate_flank_beamspace",
    "calibrate_passive_array_btr",
    "read_sio_array",
}


def __getattr__(name: str):
    if name in _SIMCAL_ARRAY_EXPORTS:
        from . import simcal_array

        return getattr(simcal_array, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


