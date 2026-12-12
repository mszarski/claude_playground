"""Array calibration from known sources: per-channel gain, phase and position errors.

Each calibration ping holds one strong echo (or source) at a known position. Sampling
every channel at the delay the nominal geometry predicts and restoring the carrier gives
one complex number per channel and ping. Without errors those are equal across channels.
With errors,

    v[c, k] = A[k] * g[c] * exp(j (phi[c] + (2 pi / lambda) u[k] . dp[c]))

for gain g, phase phi and position error dp of channel c, and unit vector u from the array
to source k. Gains come from magnitudes; phi and dp from a linear least-squares fit over
sources at different bearings (three or more for a 2-D position error).

What cannot be seen, and is fixed by convention: the mean gain (set to 1), the mean phase
(0) and the mean position error (0) of the array. They are common to every channel and
do not affect beamforming.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _gpusonar as core
from .recon.fls import array_frame, prepare


@dataclass
class ChannelErrors:
    gain: np.ndarray          # [channels], mean 1
    phase: np.ndarray         # [channels] rad, mean 0
    position: np.ndarray      # [channels, 3] body frame, m, mean 0
    residual_rms_deg: float   # phase left unexplained by the fit


def channel_responses(record, source_position) -> np.ndarray:
    """Complex response of each channel to a source at a known position: the channel's
    compressed samples at the nominal two-way delay, with the carrier restored."""
    prepare([record])
    x = record.samples.array
    s = record.samples
    c = record.environment.sound_speed
    tx = np.array(record.tx_position())
    rx = record.rx_positions()
    src = np.asarray(source_position, dtype=float)
    tau = (np.linalg.norm(src - tx) + np.linalg.norm(src - rx, axis=1)) / c
    # Exact band-limited value at the (fractional) delay: evaluate each channel's Fourier
    # series there. Linear interpolation would cost up to a few percent of amplitude,
    # differently per channel, and read as gain error.
    n = x.shape[1]
    f = np.fft.fftfreq(n, 1.0 / s.sample_rate)
    spectrum = np.fft.fft(x, axis=1)
    v = (spectrum * np.exp(2j * np.pi * f[None, :] * (tau - s.start_time)[:, None])).sum(axis=1) / n
    return v * np.exp(2j * np.pi * s.center_frequency * tau)


def estimate_channel_errors(records, source_positions, planar: bool = True) -> ChannelErrors:
    """Estimate gain, phase and element position errors from calibration pings.

    `planar` restricts position errors to the plane of the array axis and the boresight
    (two unknowns per channel), which is what sources in that plane can observe.
    """
    records = list(records)
    if len(records) != len(source_positions):
        raise ValueError("one source position per calibration ping is required")
    rec0 = records[0]
    origin, forward, across, normal = array_frame(rec0)
    rot = core.rotation_ned(*rec0.geometry.rx_pose.rpy)
    wavelength = rec0.environment.sound_speed / rec0.transmit.waveform.center()
    v = np.array([channel_responses(r, p) for r, p in zip(records, source_positions)])   # [K, C]
    n_src, n_ch = v.shape

    mag = np.abs(v) / np.median(np.abs(v), axis=1, keepdims=True)
    gain = np.median(mag, axis=0)
    gain /= gain.mean()

    # Phase of each channel relative to the array's coherent mean for that ping.
    psi = np.angle(v * np.conj(v.mean(axis=1, keepdims=True)))
    basis = [across, forward] if planar else [across, forward, normal]
    units = []
    for p in source_positions:
        d = np.asarray(p, dtype=float) - origin
        units.append(d / np.linalg.norm(d))
    units = np.array(units)                                              # [K, 3]
    k_wave = 2.0 * np.pi / wavelength
    # A source further along u is reached sooner by an element displaced along u: the
    # two-way path shortens by u . dp (receive leg only), so the restored phase rises.
    design = np.column_stack([np.ones(n_src)] + [k_wave * (units @ b) for b in basis])   # [K, 1 + dims]
    if n_src < design.shape[1]:
        raise ValueError(f"need at least {design.shape[1]} sources at different bearings")
    coeffs, *_ = np.linalg.lstsq(design, psi, rcond=None)               # [1 + dims, C]
    phase = coeffs[0] - coeffs[0].mean()
    world = sum(np.outer(coeffs[1 + i], b) for i, b in enumerate(basis))  # [C, 3] world frame
    world -= world.mean(axis=0)
    position = world @ rot                                               # world -> body (R^T applied to rows)
    residual = psi - design @ coeffs
    return ChannelErrors(gain, phase, position, float(np.degrees(np.sqrt(np.mean(residual**2)))))


@dataclass
class ElementGainPhase:
    """Per-element gain and phase errors fitted against the ideal steering vector."""

    gain: np.ndarray          # [channels], mean 1
    phase: np.ndarray         # [channels] rad, mean 0
    gain_db_rms: float        # sample std of 20*log10(gain), dB
    phase_deg_rms: float      # sample std of degrees(phase), deg
    residual_rms_deg: float   # phase residual across pings (0.0 for a single ping)

    def to_element_errors_config(self, seed: int = 0) -> dict:
        """Export fitted RMS spreads as a `receive.element_errors` config mapping."""
        return {
            "gain_db_rms": float(self.gain_db_rms),
            "phase_deg_rms": float(self.phase_deg_rms),
            "seed": int(seed),
        }


def estimate_element_gain_phase(records, target_positions) -> ElementGainPhase:
    """Estimate per-element gain and phase errors from one or more pings of a known point
    target or calibration sphere, by least squares against the ideal steering vector.

    Accepts either a single `(PingRecord, [x, y, z])` pair, a sequence of records sharing
    one `[x, y, z]` target position, or matching sequences `(records, target_positions)`.
    The record(s) are not mutated.
    """
    if hasattr(records, "samples"):
        rec_list = [records]
        pos_list = [np.asarray(target_positions, dtype=float)]
    else:
        rec_list = list(records)
        if not rec_list:
            raise ValueError("estimate_element_gain_phase: at least one calibration record is required")
        pos_arr = np.asarray(target_positions, dtype=float)
        if pos_arr.ndim == 1 and pos_arr.shape == (3,):
            pos_list = [pos_arr] * len(rec_list)
        else:
            pos_list = [np.asarray(p, dtype=float) for p in target_positions]
            if len(pos_list) != len(rec_list):
                raise ValueError("one target position per calibration ping (or a single [x, y, z]) is required")

    v = np.array([channel_responses(r.copy(), p) for r, p in zip(rec_list, pos_list)], dtype=np.complex128)
    n_pings, n_ch = v.shape
    if n_pings == 1:
        h = v[0]
    else:
        # Rank-1 SVD minimizes sum_{k, c} |v[k, c] - A[k] * h[c]|^2 in least squares.
        _, _, vt = np.linalg.svd(v, full_matrices=False)
        h = vt[0]

    mag = np.abs(h)
    mean_mag = float(np.mean(mag))
    gain = mag / mean_mag if mean_mag > 0.0 else np.ones(n_ch, dtype=float)

    ref = complex(np.mean(h))
    if abs(ref) < 1e-12:
        ref = complex(h[0])
    phase = np.angle(h * np.conj(ref))
    phase = phase - float(np.mean(phase))

    if n_pings == 1:
        residual_rms_deg = 0.0
    else:
        h_unit = gain * np.exp(1j * phase)
        denom = float(np.vdot(h_unit, h_unit).real)
        amp_fit = (v @ np.conj(h_unit)) / max(denom, 1e-30)
        res_phase = np.angle(v * np.conj(amp_fit[:, None] * h_unit[None, :]))
        residual_rms_deg = float(np.degrees(np.sqrt(np.mean(res_phase ** 2))))

    ddof = 1 if n_ch > 1 else 0
    gain_db = 20.0 * np.log10(np.maximum(gain, 1e-12))
    return ElementGainPhase(
        gain=gain,
        phase=phase,
        gain_db_rms=float(np.std(gain_db, ddof=ddof)),
        phase_deg_rms=float(np.std(np.degrees(phase), ddof=ddof)),
        residual_rms_deg=residual_rms_deg,
    )


def store_calibration(record, errors: ChannelErrors | ElementGainPhase) -> None:
    """Write estimated errors into a record's calibration tables. `core.apply_calibration`
    then removes gain and phase; the kernel uses the position offsets directly."""
    cal = record.calibration
    cal.gain = [float(g) for g in errors.gain]
    cal.phase = [float(p) for p in errors.phase]
    pos = getattr(errors, "position", None)
    if pos is not None:
        cal.position_offset = [tuple(float(x) for x in p) for p in pos]
    record.calibration = cal
