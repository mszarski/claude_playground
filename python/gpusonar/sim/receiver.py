"""Receive chain effects applied after echo synthesis: noise, the ADC, and (opt-in,
`receive.overload`) a front end that clips and recovers."""

from __future__ import annotations

import numpy as np

from .. import _gpusonar as core


def add_noise(samples: np.ndarray, rms: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise of the given RMS (per real component for complex data)."""
    if rms <= 0.0:
        return samples
    if np.iscomplexobj(samples):
        noise = rng.standard_normal(samples.shape) + 1j * rng.standard_normal(samples.shape)
        return (samples + rms * noise).astype(np.complex64)
    return add_real_noise(samples, rms, rng, cast_first=False)


_NOISE_BLOCK = 1 << 22  # 32 MiB of float64 draws, plus bounded generator scratch (ours).


def add_real_noise(samples: np.ndarray, rms: float, rng: np.random.Generator, *, cast_first: bool) -> np.ndarray:
    """Add real white noise in sample order. Self-noise rounds before addition, ordinary noise after it."""
    if (samples.dtype != np.float32 or not samples.flags.c_contiguous or samples.size <= _NOISE_BLOCK
            or type(rng) is not np.random.Generator):
        noise = rms * rng.standard_normal(samples.shape)
        return samples + noise.astype(samples.dtype) if cast_first else (samples + noise).astype(np.float32)

    from . import parallel_normal

    src = samples.ravel()
    out = np.empty_like(src)
    draws = np.empty(_NOISE_BLOCK, dtype=np.float64)
    for start in range(0, src.size, _NOISE_BLOCK):
        x = src[start:start + _NOISE_BLOCK]
        y = out[start:start + _NOISE_BLOCK]
        noise = draws[:x.size]
        parallel_normal.standard_normal(rng, noise)
        noise *= rms
        if cast_first:
            y[:] = noise
            np.add(x, y, out=y)
        else:
            np.add(x, noise, out=y)
    return out.reshape(samples.shape)


def apply_hardware_tvg(record: "core.PingRecord", samples: np.ndarray) -> np.ndarray:
    """Apply the analogue gain ramp described by the record (piecewise linear in dB)."""
    t_knots, g_knots = record.metadata.tvg_time, record.metadata.tvg_gain_db
    if len(t_knots) == 0:
        return samples
    s = record.samples
    t = s.start_time + np.arange(s.n_samples) / s.sample_rate
    gain = 10.0 ** (np.interp(t, t_knots, g_knots) / 20.0)
    return (samples * gain).astype(samples.dtype)


_ADC_BLOCK = 1 << 16  # 256 KiB per float32 temporary (ours).


def quantise(samples: np.ndarray, bits: int, full_scale: float) -> tuple[np.ndarray, float]:
    """Mid-tread ADC: round to 2^bits levels over [-full_scale, +full_scale) and clip.

    Returns the quantised samples (still in physical units) and the step size.
    """
    step = full_scale / 2.0 ** (bits - 1)
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1

    def q(x):
        return np.clip(np.rint(x / step), lo, hi) * step

    if np.iscomplexobj(samples):
        return (q(samples.real) + 1j * q(samples.imag)).astype(np.complex64), step
    if samples.dtype == np.float32 and samples.flags.c_contiguous and samples.size > _ADC_BLOCK:
        # Keep q's scalar promotion, clipping and rounding unchanged. Only the result
        # spans the frame. The temporary arrays fit in a single block.
        src = samples.ravel()
        out = np.empty_like(src)
        for start in range(0, src.size, _ADC_BLOCK):
            section = slice(start, start + _ADC_BLOCK)
            out[section] = q(src[section])
        return out.reshape(samples.shape), step
    return q(samples).astype(np.float32), step


def apply_adc(record: "core.PingRecord", samples: np.ndarray) -> np.ndarray:
    """Quantise per the record's ADC description and set its integer storage to match."""
    bits = record.metadata.adc_bits
    full_scale = record.metadata.adc_full_scale
    if bits <= 0 or not np.isfinite(full_scale):
        return samples
    out, step = quantise(samples, bits, full_scale)
    s = record.samples
    s.storage = core.StorageType.Int16 if bits <= 16 else core.StorageType.Int32
    s.storage_scale = step
    record.samples = s
    return out


def sync_chirp(t, f_start: float, f_stop: float, duration: float) -> np.ndarray:
    """The shared reference burst at times `t` after its start: a Hann-windowed linear chirp."""
    t = np.asarray(t, dtype=float)
    inside = (t >= 0.0) & (t <= duration)
    k = (f_stop - f_start) / duration
    tt = np.where(inside, t, 0.0)
    return np.where(inside, np.sin(np.pi * tt / duration) ** 2
                    * np.cos(2.0 * np.pi * (f_start * tt + 0.5 * k * tt**2)), 0.0)


def reference_times(record: "core.PingRecord", ref: dict) -> tuple[float, float]:
    """True times (after transmit) of the two reference bursts for this record's window."""
    s = record.samples
    t_end = s.start_time + s.n_samples / s.sample_rate
    return s.start_time + float(ref["lead"]), t_end - float(ref["tail"]) - float(ref["duration"])


REFERENCE_MODES = {"sync_chirp"}


def add_reference_signal(record: "core.PingRecord", sonar, clocks: dict) -> None:
    """Sum the shared synchronisation reference into each board's reference input, as that
    board's own (wrong) sample clock sees it."""
    ref = sonar.config["receive"].get("reference")
    if not ref:
        return
    if ref.get("mode") not in REFERENCE_MODES:
        # A misspelt mode used to remove the reference silently (audit A15).
        raise ValueError(f"receive.reference.mode {ref.get('mode')!r}: the simulated modes are {sorted(REFERENCE_MODES)}")
    if record.samples.is_complex():
        return
    s = record.samples
    x = s.array
    t_a, t_b = reference_times(record, ref)
    n = np.arange(s.n_samples)
    for board, channel in enumerate(ref["channels"]):
        if channel not in record.metadata.channel_element:
            continue
        row = record.metadata.channel_element.index(channel)
        if ref.get("dedicated"):
            x[row] = 0.0                      # a reference input has no hydrophone on it
        offset = clocks["offset"][board]
        drift = clocks["drift_ppm"][board] * 1e-6
        t_true = s.start_time + offset + n / (s.sample_rate * (1.0 + drift))
        for t0 in (t_a, t_b):
            x[row] += float(ref["level"]) * sync_chirp(t_true - t0, ref["f_start"], ref["f_stop"],
                                                       ref["duration"]).astype(np.float32)
    s.array = x
    record.samples = s


def apply_channel_errors(record: "core.PingRecord", errors: dict) -> None:
    """Impose per-channel gain and phase errors on the samples (the truth a calibration has
    to find), then leave the record's calibration tables neutral: the processor starts
    without them. Position errors were already used by the synthesis."""
    s = record.samples
    x = s.array
    n_ch = x.shape[0]
    gain = np.asarray(errors.get("gain", np.ones(n_ch)), dtype=float)
    phase = np.asarray(errors.get("phase", np.zeros(n_ch)), dtype=float)
    if np.any(gain != 1.0) or np.any(phase != 0.0):
        factor = gain * np.exp(1j * phase)
        kind = s.kind
        if np.iscomplexobj(x):
            s.array = (x * factor[:, None]).astype(np.complex64)
        else:
            # A phase shift of a real signal: rotate its analytic signal and take the real part.
            spectrum = np.fft.rfft(x, axis=1)
            s.array = np.fft.irfft(spectrum * factor[:, None], n=x.shape[1], axis=1).astype(np.float32)
        s.kind = kind
        record.samples = s
    cal = record.calibration
    cal.position_offset = [(0.0, 0.0, 0.0)] * n_ch
    record.calibration = cal


# --- overload and recovery of the front end (`receive.overload`) --------------------------------
#
# A behavioural model: no claim about any particular board. Everything is carried in the
# record's own sample units, volts at the ADC with the whole of `receive.gain_db` applied
# (the simulator's echoes are made that way), so a limit given in volts at the input stage's
# output is first referred to the ADC through the gain that follows that stage.
#
#   x  -> gain switch a(t) -> input stage: limit, dead time, gain recovery
#      -> AC coupling (one-pole high-pass) -> `receive.tvg` ramp -> ADC: limit, dead time, recovery
#
# One limiting stage, for input u, limits -L_n and +L_p, dead time T_d, recovery time
# constant tau_g, with tau the time since the stage last clipped (its own channel, or any
# channel of its board when the stage is shared):
#
#   clipped (u >= L_p or u <= -L_n):   y = the rail
#   0 < tau <= T_d:                    y = the rail it last hit (`dead_output: rail`) or 0
#   tau > T_d:                         y = g u,   g = 1 - exp(-(tau - T_d) / tau_g)   (1 if tau_g = 0)
#
# The coupling capacitor between the stages: v_C' = (y1 - v_C) / tau_c, tau_c = 1 / (2 pi f_c),
# output y2 = y1 - v_C. The capacitor follows the mean of what the input stage puts out. An
# undistorted or symmetrically clipped burst has no mean and leaves no charge. A burst whose
# clipped output has mean m for a time T (unequal rails; the rail held through the dead time)
# leaves v_C = m (1 - exp(-T / tau_c)), and after it the output is the signal minus
# v_C exp(-t / tau_c): an offset that decays with the corner's time constant and, where it
# exceeds the ADC's full scale after the gain behind the capacitor, holds the ADC on its rail
# for tau_c ln(|v_C| / full scale). In samples it is the bilinear transform of s / (s + 1 / tau_c)
# with the corner pre-warped: unit gain and the right phase in the band, and a step decaying
# by (1 - k) / (1 + k) a sample, k = tan(pi f_c / fs), which is exp(-1 / (fs tau_c)) to k^2 / 3.

STAGE_KEYS = {"limit_v", "gain_db", "dead_time", "dead_output", "recovery_tau", "scope", "clip"}
OVERLOAD_KEYS = {"preamp", "adc", "highpass_corner_hz", "gain_switch"}
FLAG_PREAMP, FLAG_ADC, FLAG_HELD = 1, 2, 4
GROUP_ROWS = 4                  # channels passed through the model together when no stage is shared


def _stage_config(cfg: dict, name: str) -> dict:
    unknown = set(cfg) - STAGE_KEYS
    if unknown:
        raise ValueError(f"receive.overload.{name}: unknown keys {sorted(unknown)}")
    out = {"dead_time": float(cfg.get("dead_time", 0.0)), "recovery_tau": float(cfg.get("recovery_tau", 0.0)),
           "dead_output": str(cfg.get("dead_output", "rail")), "scope": str(cfg.get("scope", "channel"))}
    if out["dead_output"] not in ("rail", "zero"):
        raise ValueError(f"receive.overload.{name}.dead_output: rail or zero")
    if out["scope"] not in ("channel", "board"):
        raise ValueError(f"receive.overload.{name}.scope: channel or board")
    if out["dead_time"] < 0.0 or out["recovery_tau"] < 0.0:
        raise ValueError(f"receive.overload.{name}: dead_time and recovery_tau must not be negative")
    return out


def overload_config(sonar) -> dict | None:
    """The front-end model of a sonar's `receive.overload` block, limits referred to the ADC;
    None when the key is absent (the receiver is then exactly what it was).

        receive:
          overload:
            preamp: {limit_v, gain_db, dead_time, dead_output, recovery_tau, scope}
            highpass_corner_hz: f
            adc: {limit_v, clip, dead_time, dead_output, recovery_tau, scope}
            gain_switch: {gain_db, until, ramp, report}

    Nothing here has a hardware value as its default: `preamp` is modelled only when given
    (its `limit_v`, volts at its output, is required; `gain_db`, the gain up to that output,
    defaults to all of `receive.gain_db`); the coupling only when `highpass_corner_hz` is
    given; the ADC limit is `receive.adc_full_scale` (`adc.limit_v` replaces it, `adc.clip:
    false` removes it); dead times and recovery time constants are 0 unless given."""
    rx = sonar.config["receive"]
    if rx.get("overload") is None:
        return None
    cfg = dict(rx["overload"] or {})
    unknown = set(cfg) - OVERLOAD_KEYS
    if unknown:
        raise ValueError(f"receive.overload: unknown keys {sorted(unknown)}")
    total_gain = float(rx.get("gain_db", 0.0))

    def limits(value, scale):
        pair = [float(v) for v in value] if isinstance(value, (list, tuple)) else [float(value)] * 2
        if len(pair) != 2 or min(pair) <= 0.0:
            raise ValueError("receive.overload: limit_v is a positive number or [negative rail, positive rail] magnitudes")
        return pair[0] * scale, pair[1] * scale

    out = {"preamp": None, "adc": None, "highpass_corner_hz": None, "gain_switch": None}
    if cfg.get("preamp") is not None:
        stage = _stage_config(cfg["preamp"], "preamp")
        if cfg["preamp"].get("limit_v") is None:
            raise ValueError("receive.overload.preamp needs limit_v (V at the input stage's output; no default)")
        gain = float(cfg["preamp"].get("gain_db", total_gain))
        stage["gain_db"] = gain
        stage["limit"] = limits(cfg["preamp"]["limit_v"], 10.0 ** ((total_gain - gain) / 20.0))
        out["preamp"] = stage
    adc = dict(cfg.get("adc") or {})
    if adc.get("clip", True):
        level = adc.get("limit_v", rx.get("adc_full_scale"))
        if level is not None and np.all(np.isfinite(np.asarray(level, dtype=float))):
            stage = _stage_config(adc, "adc")
            stage["limit"] = limits(level, 1.0)
            out["adc"] = stage
    if cfg.get("highpass_corner_hz") is not None:
        out["highpass_corner_hz"] = float(cfg["highpass_corner_hz"])
        if out["highpass_corner_hz"] <= 0.0:
            raise ValueError("receive.overload.highpass_corner_hz must be positive")
    if cfg.get("gain_switch") is not None:
        g = dict(cfg["gain_switch"])
        unknown = set(g) - {"gain_db", "until", "ramp", "report"}
        if unknown:
            raise ValueError(f"receive.overload.gain_switch: unknown keys {sorted(unknown)}")
        if g.get("gain_db") is None:
            raise ValueError("receive.overload.gain_switch needs gain_db (the gain change while transmitting, dB; no default)")
        until = float(g["until"]) if g.get("until") is not None else float(sonar.waveform_config["duration"])
        ramp = max(float(g.get("ramp", 0.0)), 1.0 / sonar.sample_rate)
        out["gain_switch"] = {"gain_db": float(g["gain_db"]), "until": until, "ramp": ramp, "report": bool(g.get("report", True))}
    return out


def report_gain_switch(record: "core.PingRecord", cfg: dict | None) -> None:
    """Write a reported gain switch into the record's hardware gain ramp (existing fields:
    metadata.tvg_time, tvg_gain_db), so that a processor undoes it as it undoes any ramp."""
    g = (cfg or {}).get("gain_switch")
    if not g or not g["report"]:
        return
    meta = record.metadata
    if len(meta.tvg_time):
        raise ValueError("receive.overload.gain_switch with report: true cannot be combined with receive.tvg / "
                         "gain_ramp (one ramp in the record); set report: false")
    meta.tvg_time = [g["until"], g["until"] + g["ramp"]]
    meta.tvg_gain_db = [g["gain_db"], 0.0]
    record.metadata = meta


def gain_switch_db(g: dict, t: np.ndarray) -> np.ndarray:
    """Gain (dB) of the transmit-time gain switch at times t after transmit: `gain_db` up
    to `until`, then linear in dB to 0 over `ramp` (held flat outside, as a record's ramp)."""
    return np.interp(t, [g["until"], g["until"] + g["ramp"]], [g["gain_db"], 0.0])


def limit_stage(u: np.ndarray, sample_rate: float, limit, dead_time: float = 0.0, recovery_tau: float = 0.0,
                dead_output: str = "rail", shared: bool = False):
    """One limiting stage (the comment above) on u [G, N]: (y, clipped, dead, gain). With
    `shared` the G rows share the dead time and the gain recovery (a stage common to a board).
    `dead`: inside a dead time and not on a rail; `gain`: the recovery gain (0 while clipped or dead)."""
    lo, hi = float(limit[0]), float(limit[1])
    up, down = u >= hi, u <= -lo
    clipped = up | down
    if not clipped.any():
        return u, clipped, clipped, np.ones(u.shape)
    if dead_time == 0.0 and recovery_tau == 0.0 and not shared:
        return np.clip(u, -lo, hi), clipped, np.zeros_like(clipped), np.where(clipped, 0.0, 1.0)
    idx = np.arange(u.shape[1])
    last = np.maximum.accumulate(np.where(clipped, idx[None, :], -1), axis=1)
    rail = np.where(up, hi, np.where(down, -lo, 0.0))
    since = np.where(last >= 0, (idx[None, :] - last) / sample_rate, np.inf)
    if shared:
        group = last.max(axis=0)[None, :]
        since_group = np.broadcast_to(np.where(group >= 0, (idx[None, :] - group) / sample_rate, np.inf), u.shape)
    else:
        since_group = since
    if recovery_tau > 0.0:
        gain = -np.expm1(-np.maximum(since_group - dead_time, 0.0) / recovery_tau)       # 1 where never clipped (inf)
    else:
        gain = np.ones(u.shape)
    gain = np.where(since_group <= dead_time, 0.0, gain)
    held = (since > 0.0) & (since <= dead_time)
    y = gain * u
    if dead_output == "rail":
        y = np.where(held, np.take_along_axis(rail, np.maximum(last, 0), axis=1), y)
    y = np.where(clipped, rail, y)
    return y, clipped, (since_group <= dead_time) & ~clipped, np.where(clipped, 0.0, gain)


def coupling_highpass(y: np.ndarray, sample_rate: float, corner_hz: float) -> np.ndarray:
    """The AC coupling: the one-pole high-pass s / (s + 2 pi f_c) by the bilinear transform
    (corner pre-warped), the capacitor uncharged before the first sample."""
    from scipy.signal import lfilter
    k = float(np.tan(np.pi * corner_hz / sample_rate))
    return lfilter([1.0 / (1.0 + k), -1.0 / (1.0 + k)], [1.0, -(1.0 - k) / (1.0 + k)], y, axis=-1)


def apply_front_end(record: "core.PingRecord", samples: np.ndarray, cfg: dict, pre: np.ndarray | None = None,
                    truth: dict | None = None, arrays: bool = False) -> np.ndarray:
    """Pass the record's samples (after noise) through the overload model `cfg`
    (`overload_config`). `pre` [C, M]: what reached the inputs in the M sample periods before
    the window opened; the model runs over it first so that the window starts with the state
    the front end is really in, and only the window is returned. This replaces
    `apply_hardware_tvg`: the record's ramp is applied here, at the input stage when it is the
    reported gain switch and ahead of the ADC otherwise.

    `truth` (a dict) receives, per channel: `peak_db_re_preamp_limit`, `peak_db_re_adc_limit`
    (the strongest drive into each stage against its rail, pre-window included; nan without
    that stage), `clipped_fraction` (of the window), `last_overload_time` (s after transmit of
    the last sample on a rail or dead; nan if never), and with `arrays` also `time` [N],
    `flags` [C, N] (bit 1: input stage on its rail, 2: ADC on its rail, 4: inside a dead
    time), `gain` [C, N] (the stages' recovery gain, 0 while clipped or dead; the gain switch
    is not in it), `offset` [C, N] (what the input stage's stuck output leaves at the ADC
    input: after an overload, the decaying charge of the coupling capacitor) and `pre_samples`."""
    if np.iscomplexobj(samples):
        raise ValueError("receive.overload needs passband samples (receive.kind: real): a complex envelope cannot be clipped")
    s = record.samples
    fs, n = s.sample_rate, samples.shape[1]
    n_ch = samples.shape[0]
    m = 0 if pre is None else pre.shape[1]
    t = s.start_time + (np.arange(n + m) - m) / fs
    switch = cfg.get("gain_switch")
    t_knots, g_knots = record.metadata.tvg_time, record.metadata.tvg_gain_db
    ramp = 10.0 ** (np.interp(t, t_knots, g_knots) / 20.0) if len(t_knots) and not (switch and switch["report"]) else None
    switch_gain = 10.0 ** (gain_switch_db(switch, t) / 20.0) if switch else None
    pa, adc, corner = cfg.get("preamp"), cfg.get("adc"), cfg.get("highpass_corner_hz")
    boards = np.asarray(list(record.metadata.channel_board), dtype=int)
    if len(boards) != n_ch:
        boards = np.zeros(n_ch, dtype=int)
    if any(st is not None and st["scope"] == "board" for st in (pa, adc)):
        groups = [np.nonzero(boards == b)[0] for b in np.unique(boards)]
    else:
        groups = [np.arange(i, min(i + GROUP_ROWS, n_ch)) for i in range(0, n_ch, GROUP_ROWS)]
    out = np.empty(samples.shape, dtype=np.float32)
    want = truth is not None
    if want:
        peak = {"preamp": np.full(n_ch, np.nan), "adc": np.full(n_ch, np.nan)}
        last_time = np.full(n_ch, np.nan)
        clipped_fraction = np.zeros(n_ch)
        if arrays:
            flags = np.zeros((n_ch, n), dtype=np.uint8)
            gain_out = np.ones((n_ch, n), dtype=np.float32)
            offset_out = np.zeros((n_ch, n), dtype=np.float32)

    def drive(u, limit):
        return 20.0 * np.log10(np.maximum(np.max(np.maximum(u / limit[1], -u / limit[0]), axis=1), 1e-300))

    for rows in groups:
        u = np.empty((len(rows), n + m))
        if m:
            u[:, :m] = pre[rows]
        u[:, m:] = samples[rows]
        if switch_gain is not None:
            u *= switch_gain
        flag = np.zeros(u.shape, dtype=np.uint8)
        gain = None
        stuck = None                                     # what the input stage's overload leaves at the ADC input beside the signal
        y = u
        if pa is not None:
            if want:
                peak["preamp"][rows] = drive(u, pa["limit"])
            y, clipped, dead, gain = limit_stage(u, fs, pa["limit"], pa["dead_time"], pa["recovery_tau"], pa["dead_output"],
                                                 pa["scope"] == "board")
            if clipped.any():
                flag |= clipped * np.uint8(FLAG_PREAMP) | dead * np.uint8(FLAG_HELD)
                stuck = True
        if corner is not None:
            y = coupling_highpass(y, fs, corner)
        if stuck is not None:
            # The output less the signal at the recovery gain: the limiter's error while it lasts,
            # then the charge it left on the capacitor.
            stuck = (y - gain * (coupling_highpass(u, fs, corner) if corner is not None else u)) if want and arrays else None
        if ramp is not None:
            y = y * ramp
            if stuck is not None:
                stuck = stuck * ramp
        if adc is not None:
            if want:
                peak["adc"][rows] = drive(y, adc["limit"])
            y, clipped, dead, g = limit_stage(y, fs, adc["limit"], adc["dead_time"], adc["recovery_tau"], adc["dead_output"],
                                              adc["scope"] == "board")
            if clipped.any():
                flag |= clipped * np.uint8(FLAG_ADC) | dead * np.uint8(FLAG_HELD)
                gain = g if gain is None else gain * g
        out[rows] = y[:, m:]
        if want:
            busy = flag != 0
            any_busy = busy.any(axis=1)
            last_index = busy.shape[1] - 1 - np.argmax(busy[:, ::-1], axis=1)
            last_time[rows] = np.where(any_busy, t[last_index], np.nan)
            if n:
                clipped_fraction[rows] = np.mean((flag[:, m:] & (FLAG_PREAMP | FLAG_ADC)) != 0, axis=1)
            if arrays:
                flags[rows] = flag[:, m:]
                if gain is not None:
                    gain_out[rows] = gain[:, m:]
                if stuck is not None:
                    offset_out[rows] = stuck[:, m:]
    if want:
        truth.update(peak_db_re_preamp_limit=peak["preamp"], peak_db_re_adc_limit=peak["adc"],
                     clipped_fraction=clipped_fraction, last_overload_time=last_time,
                     pre_window_samples=int(m), start_time=float(s.start_time), sample_rate=float(fs))
        if arrays:
            truth.update(time=t[m:], flags=flags, gain=gain_out, offset=offset_out)
            if m:
                truth["pre_samples"] = np.asarray(pre, dtype=np.float32)
    return out


def overload_intervals(flags: np.ndarray, time: np.ndarray, merge_gap: float = 0.0, mask: int = 0xFF) -> list:
    """[(t_first, t_last), ...] of the samples of one channel where `flags & mask` is set,
    intervals closer than `merge_gap` seconds joined (a clipped carrier leaves its rail
    twice a cycle: give a period of the lowest frequency)."""
    on = np.nonzero((np.asarray(flags) & mask) != 0)[0]
    if len(on) == 0:
        return []
    dt = float(time[1] - time[0]) if len(time) > 1 else 0.0
    breaks = np.nonzero(np.diff(on) * dt > merge_gap + 1.5 * dt)[0]
    first = np.concatenate([[on[0]], on[breaks + 1]])
    last = np.concatenate([on[breaks], [on[-1]]])
    return [(float(time[a]), float(time[b])) for a, b in zip(first, last)]


def recovery_time(truth: dict, after: float, gain_tolerance_db: float, offset_tolerance: float) -> np.ndarray:
    """Per channel, the time (s after transmit, not before `after`) from which the front end
    stays within tolerance to the end of the window: no stage on its rail or dead, the
    recovery gain within `gain_tolerance_db` of 1, and the offset left at the ADC input below
    `offset_tolerance` (sample units). `truth` from `apply_front_end(..., arrays=True)`.
    `after` itself where a channel is never outside; inf where it has not come back by the end."""
    t = truth["time"]
    bad = (truth["flags"] != 0) | (truth["gain"] < 10.0 ** (-abs(gain_tolerance_db) / 20.0)) | (np.abs(truth["offset"]) > offset_tolerance)
    bad = bad & (t[None, :] >= after)
    out = np.full(bad.shape[0], float(after))
    any_bad = bad.any(axis=1)
    last = bad.shape[1] - 1 - np.argmax(bad[:, ::-1], axis=1)
    out[any_bad] = t[last[any_bad]] + 1.0 / truth["sample_rate"]
    out[any_bad & (last == bad.shape[1] - 1)] = np.inf
    return out


def apply_channel_factors(x: np.ndarray, errors: dict | None) -> np.ndarray:
    """The per-channel gain and phase errors of `apply_channel_errors` on a bare array of real samples."""
    if errors is None or (errors.get("gain") is None and errors.get("phase") is None):
        return x
    n_ch = x.shape[0]
    factor = np.asarray(errors.get("gain", np.ones(n_ch)), dtype=float) * np.exp(1j * np.asarray(errors.get("phase", np.zeros(n_ch)), dtype=float))
    return np.fft.irfft(np.fft.rfft(x, axis=1) * factor[:, None], n=x.shape[1], axis=1)


# --- opt-in analogue front-end filter (`receive.analog_filter`) & impairments (`receive.impairments`) ---
#
# Sources, equations and status words (`docs/ASSUMPTIONS_AND_REFERENCES.md`):
#   * Classical continuous-time and bilinear-transformed digital second-order-section (SOS)
#     prototypes via `scipy.signal.{butter, cheby1, bessel}` (`confirmed` against SciPy and
#     exact closed forms):
#       - Butterworth:   |H(i w)|^2 = 1 / (1 + (w / w_c)^(2 N)),
#                        B_n = integral_0^inf |H(f)|^2 df = f_c (pi / 2N) / sin(pi / 2N) (`ours`).
#       - Chebyshev-I:   |H(i w)|^2 = 1 / (1 + eps^2 T_N^2(w / w_c)), eps^2 = 10^(R_dB / 10) - 1.
#       - Thompson-Bessel (`norm='delay'`): H(s) = theta_N(0) / theta_N(s / w_0), maximally flat
#                        group delay tau_g(0) = 1 / w_0 (Thomson, Proc. IEE 96(44):487-490, 1949,
#                        `via secondary`; pole-zero group-delay sum in `analog_filter_group_delay`
#                        is `ours`).
#   * Complex-baseband evaluation of RF transfer function H_a(i 2 pi (f_c + f_bb)) in `exp(+i w t)`
#     convention (`ours`), preserving asymmetric low-end AC-coupling / bandpass roll-off and
#     non-linear group-delay dispersion tau_g(f) = -d(arg H)/d(2 pi f) > 0.
#   * Flank PMM6081 sensitivity diagnostic (`flank_hfm_filter_sensitivity`, `ours`): evaluates
#     matched-filter loss, range bias, and 3-row (`up = (-0.75, -0.20, +0.75)` m) Vernier phase /
#     elevation sensitivity against a candidate corner (note: `hardware.boards.highpass_hz: 100.0`
#     in `configs/sonars/flank_long_range_3row.yaml` is `unconfirmed` hardware metadata and is
#     never hard-coded as an active default; callers pass `filter_cfg` explicitly).
#   * Quadrature I/Q imbalance (`apply_impairments`, `iq_image_rejection_db`): widely-linear baseband
#     model z' = K_1 z + K_2 conj(z) with closed-form image-rejection ratio
#         IRR = |K_1|^2 / |K_2|^2 = (1 + alpha^2 + 2 alpha cos psi) / (1 + alpha^2 - 2 alpha cos psi),
#     alpha = 10^(DeltaG_dB / 20) (B. Razavi, RF Microelectronics, 2nd ed., Sec. 4.4, Eq. 4.35, and
#     M. Valkama et al., IEEE Trans. Signal Process. 49(10):2335-2344, 2001, `via secondary`;
#     symmetric branch gains a_I = alpha^(1/2), a_Q = alpha^(-1/2) derivation `ours`).
#   * Our chain order `noise -> analog_filter -> overload -> impairments -> adc` and its code are
#     `ours`. A related idea (an analog front-end with oscillator/IQ/DC impairments) is in
#     `NVIDIA/cuRF` v0.1.0 (`Apache-2.0`), read at README / architecture-document level only
#     (docs/OPEN_SOURCE.md 3.15); whether any of its source files was opened is not recorded.

ANALOG_FILTER_FAMILIES = ("butterworth", "chebyshev1", "bessel")
ANALOG_FILTER_BTYPES = ("bandpass", "highpass", "lowpass")
ANALOG_FILTER_KEYS = {
    "family", "order", "btype", "cutoff_hz", "ripple_db",
    "compensate_group_delay", "channel_cutoff_scale", "norm", "enabled",
}
IMPAIRMENTS_KEYS = {
    "phase_noise_deg_rms", "lo_phase_error_deg_rms",
    "iq_gain_imbalance_db", "iq_phase_imbalance_deg",
    "dc_offset", "enabled",
}
ELEMENT_ERRORS_KEYS = {
    "gain_db_rms", "phase_deg_rms", "position_m_rms", "seed", "enabled",
}

_FAMILY_ALIASES = {"butter": "butterworth", "butterworth": "butterworth",
                   "cheby1": "chebyshev1", "chebyshev1": "chebyshev1",
                   "bessel": "bessel"}


def _extract_rx_subblock(source, key: str):
    if source is None:
        return None
    if hasattr(source, "config"):
        return (source.config.get("receive") or {}).get(key)
    if isinstance(source, dict) and "receive" in source and isinstance(source["receive"], dict):
        return source["receive"].get(key)
    return source


def analog_filter_config(source) -> dict | None:
    """Validate and normalise `receive.analog_filter` (`ours`, opt-in; returns `None` when absent
    or `enabled: false` so default simulation paths stay untouched)."""
    raw = _extract_rx_subblock(source, "analog_filter")
    if raw is None or raw is False:
        return None
    if not isinstance(raw, dict):
        raise ValueError("receive.analog_filter must be a mapping")
    unknown = set(raw) - ANALOG_FILTER_KEYS
    if unknown:
        raise ValueError(f"receive.analog_filter: unknown keys {sorted(unknown)}")
    if not bool(raw.get("enabled", True)):
        return None
    fam_key = str(raw.get("family", "butterworth")).lower()
    if fam_key not in _FAMILY_ALIASES:
        raise ValueError(f"receive.analog_filter.family {fam_key!r}: use one of {ANALOG_FILTER_FAMILIES}")
    family = _FAMILY_ALIASES[fam_key]
    order = int(raw.get("order", 4))
    if order < 1:
        raise ValueError("receive.analog_filter.order must be >= 1")
    if raw.get("cutoff_hz") is None:
        raise ValueError("receive.analog_filter needs cutoff_hz")
    cutoff_raw = raw["cutoff_hz"]
    is_seq = isinstance(cutoff_raw, (list, tuple, np.ndarray)) and np.ndim(cutoff_raw) > 0
    btype = str(raw.get("btype", "bandpass" if is_seq else "highpass")).lower()
    if btype not in ANALOG_FILTER_BTYPES:
        raise ValueError(f"receive.analog_filter.btype {btype!r}: use one of {ANALOG_FILTER_BTYPES}")
    if btype == "bandpass":
        if not is_seq or len(cutoff_raw) != 2:
            raise ValueError("receive.analog_filter: bandpass needs cutoff_hz: [f_lo, f_hi]")
        f_lo, f_hi = float(cutoff_raw[0]), float(cutoff_raw[1])
        if f_lo <= 0.0 or f_hi <= f_lo:
            raise ValueError("receive.analog_filter: bandpass cutoff_hz must satisfy 0 < f_lo < f_hi")
        cutoff: float | tuple[float, float] = (f_lo, f_hi)
    else:
        if is_seq:
            raise ValueError(f"receive.analog_filter: {btype} needs a scalar cutoff_hz")
        cutoff = float(cutoff_raw)
        if cutoff <= 0.0:
            raise ValueError("receive.analog_filter: cutoff_hz must be positive")
    ripple_db = float(raw.get("ripple_db", 0.5))
    if ripple_db <= 0.0:
        raise ValueError("receive.analog_filter.ripple_db must be positive")
    norm = str(raw.get("norm", "phase")).lower()
    if norm not in ("phase", "mag", "delay"):
        raise ValueError("receive.analog_filter.norm must be 'phase', 'mag', or 'delay'")
    ch_scale = None
    if raw.get("channel_cutoff_scale") is not None:
        ch_scale = np.asarray(raw["channel_cutoff_scale"], dtype=float)
        if ch_scale.ndim != 1 or np.any(ch_scale <= 0.0):
            raise ValueError("receive.analog_filter.channel_cutoff_scale must be a 1-D sequence of positive numbers")
    return {
        "family": family,
        "order": order,
        "btype": btype,
        "cutoff_hz": cutoff,
        "ripple_db": ripple_db,
        "compensate_group_delay": bool(raw.get("compensate_group_delay", False)),
        "channel_cutoff_scale": ch_scale,
        "norm": norm,
    }


def _scaled_cutoff(cutoff, scale: float):
    if isinstance(cutoff, tuple):
        return (cutoff[0] * scale, cutoff[1] * scale)
    return float(cutoff) * scale


def _max_cutoff_hz(cutoff) -> float:
    return float(cutoff[1] if isinstance(cutoff, tuple) else cutoff)


def _min_cutoff_hz(cutoff) -> float:
    return float(cutoff[0] if isinstance(cutoff, tuple) else cutoff)


def _design_digital_sos(cfg: dict, sample_rate: float, cutoff_scale: float = 1.0) -> np.ndarray:
    from scipy import signal
    wn = _scaled_cutoff(cfg["cutoff_hz"], cutoff_scale)
    if _max_cutoff_hz(wn) >= 0.5 * sample_rate:
        raise ValueError(f"receive.analog_filter: cutoff_hz {wn} must be below Nyquist ({0.5 * sample_rate:g} Hz)")
    fam, order, btype = cfg["family"], cfg["order"], cfg["btype"]
    if fam == "butterworth":
        return signal.butter(order, wn, btype=btype, fs=sample_rate, output="sos")
    if fam == "chebyshev1":
        return signal.cheby1(order, cfg["ripple_db"], wn, btype=btype, fs=sample_rate, output="sos")
    return signal.bessel(order, wn, btype=btype, norm=cfg["norm"], fs=sample_rate, output="sos")


def _design_analog_zpk(cfg: dict, cutoff_scale: float = 1.0):
    from scipy import signal
    wn_hz = _scaled_cutoff(cfg["cutoff_hz"], cutoff_scale)
    wn_rad = (2.0 * np.pi * wn_hz[0], 2.0 * np.pi * wn_hz[1]) if isinstance(wn_hz, tuple) else 2.0 * np.pi * wn_hz
    fam, order, btype = cfg["family"], cfg["order"], cfg["btype"]
    if fam == "butterworth":
        return signal.butter(order, wn_rad, btype=btype, analog=True, output="zpk")
    if fam == "chebyshev1":
        return signal.cheby1(order, cfg["ripple_db"], wn_rad, btype=btype, analog=True, output="zpk")
    return signal.bessel(order, wn_rad, btype=btype, norm=cfg["norm"], analog=True, output="zpk")


def analog_filter_response(cfg: dict, freqs_hz, sample_rate: float | None = None, *,
                           analog: bool = False, cutoff_scale: float = 1.0) -> np.ndarray:
    """Complex transfer function H(f) at `freqs_hz` (Hz; negative frequencies return 0 for one-sided RF).

    Uses the digital bilinear-transform SOS response when `sample_rate` is given and `not analog`
    (provided `cutoff_hz < sample_rate / 2`), and the continuous-time Laplace `s = +i 2 pi f`
    prototype otherwise (used for complex-baseband records centred at arbitrary RF `f_c`).
    """
    from scipy import signal
    c = analog_filter_config(cfg)
    if c is None:
        return np.ones_like(np.asarray(freqs_hz, dtype=float), dtype=np.complex128)
    f = np.asarray(freqs_hz, dtype=float)
    out = np.zeros(f.shape, dtype=np.complex128)
    pos = f >= 0.0
    if not np.any(pos):
        return out
    wn = _scaled_cutoff(c["cutoff_hz"], cutoff_scale)
    use_digital = (not analog) and (sample_rate is not None) and (_max_cutoff_hz(wn) < 0.5 * float(sample_rate))
    if use_digital:
        fs = float(sample_rate)
        in_nyq = pos & (f <= 0.5 * fs)
        if np.any(in_nyq):
            sos = _design_digital_sos(c, fs, cutoff_scale=cutoff_scale)
            _, h = signal.sosfreqz(sos, worN=f[in_nyq], fs=fs)
            out[in_nyq] = h
        return out
    z, p, k_gain = _design_analog_zpk(c, cutoff_scale=cutoff_scale)
    _, h = signal.freqs_zpk(z, p, k_gain, worN=2.0 * np.pi * f[pos])
    out[pos] = h
    return out


def analog_filter_group_delay(cfg: dict, freqs_hz, sample_rate: float | None = None, *,
                              analog: bool = False, cutoff_scale: float = 1.0) -> np.ndarray:
    """Group delay tau_g(f) = -d(arg H)/d(2 pi f) in seconds at `freqs_hz` (Hz)."""
    c = analog_filter_config(cfg)
    f = np.asarray(freqs_hz, dtype=float)
    scalar = f.ndim == 0
    f1 = np.atleast_1d(f)
    if c is None:
        res = np.zeros_like(f1, dtype=float)
        return float(res[0]) if scalar else res

    wn = _scaled_cutoff(c["cutoff_hz"], cutoff_scale)
    use_digital = (not analog) and (sample_rate is not None) and (_max_cutoff_hz(wn) < 0.5 * float(sample_rate))
    if not use_digital:
        # Exact analytical pole-zero group delay: -d/dw [sum arg(i w - z_m) - sum arg(i w - p_n)]
        # Since d/dw arg(sigma + i (w - w0)) = -sigma / (sigma^2 + (w - w0)^2):
        # tau_g(w) = sum_n (-Re p_n) / |i w - p_n|^2 - sum_m (-Re z_m) / |i w - z_m|^2
        # (zeros on the imaginary axis, Re z_m == 0, contribute 0 away from the null).
        z, p, _ = _design_analog_zpk(c, cutoff_scale=cutoff_scale)
        jw = 1j * 2.0 * np.pi * f1[:, None]
        tau = np.zeros(len(f1), dtype=float)
        if len(p):
            tau += np.sum((-np.real(p)[None, :]) / np.maximum(np.abs(jw - p[None, :]) ** 2, 1e-60), axis=1)
        if len(z):
            nz = np.abs(np.real(z)) > 1e-15
            if np.any(nz):
                zz = z[nz]
                tau -= np.sum((-np.real(zz)[None, :]) / np.maximum(np.abs(jw - zz[None, :]) ** 2, 1e-60), axis=1)
        return float(tau[0]) if scalar else tau

    # Digital SOS: central finite difference on unwrapped phase around each frequency.
    fs = float(sample_rate)
    df = np.maximum(1e-4 * np.maximum(f1, 1.0), 1e-3)
    f_lo = np.clip(f1 - df, 0.0, 0.5 * fs - 1e-9)
    f_hi = np.clip(f1 + df, 1e-9, 0.5 * fs)
    span = np.maximum(f_hi - f_lo, 1e-12)
    h_lo = analog_filter_response(c, f_lo, fs, analog=False, cutoff_scale=cutoff_scale)
    h_hi = analog_filter_response(c, f_hi, fs, analog=False, cutoff_scale=cutoff_scale)
    dphi = np.angle(h_hi * np.conj(h_lo))
    tau = -dphi / (2.0 * np.pi * span)
    return float(tau[0]) if scalar else tau


def _reference_frequency(c: dict, sample_rate: float, center_frequency: float = 0.0,
                         band_hz=None) -> float:
    if center_frequency > 0.0:
        return float(center_frequency)
    if band_hz is not None:
        return 0.5 * (float(band_hz[0]) + float(band_hz[1]))
    if c["btype"] == "bandpass":
        return 0.5 * (c["cutoff_hz"][0] + c["cutoff_hz"][1])
    if c["btype"] == "lowpass":
        return 0.0
    return min(2.0 * float(c["cutoff_hz"]), 0.25 * float(sample_rate))


def apply_analog_filter(record: "core.PingRecord | None", samples: np.ndarray, cfg: dict, *,
                        sample_rate: float | None = None, center_frequency: float | None = None) -> np.ndarray:
    """Apply `receive.analog_filter` to real passband or complex baseband `samples` (`[C, N]` or `[N]`)."""
    from scipy import fft as sp_fft
    from scipy import signal

    c = analog_filter_config(cfg)
    if c is None:
        return samples

    x = np.asarray(samples)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[None, :]
    n_ch, n_samp = x.shape
    if n_samp == 0:
        return samples

    fs = float(sample_rate if sample_rate is not None else record.samples.sample_rate)
    fc = float(center_frequency if center_frequency is not None
               else (record.samples.center_frequency if record is not None else 0.0))

    scales = c["channel_cutoff_scale"]
    if scales is not None:
        if len(scales) == n_ch:
            row_scales = scales
        elif n_ch % len(scales) == 0:
            # e.g. 3 rows of 32 channels given 3 row scales
            row_scales = np.repeat(scales, n_ch // len(scales))
        else:
            raise ValueError(f"receive.analog_filter.channel_cutoff_scale length {len(scales)} does not match {n_ch} channels")
    else:
        row_scales = None

    if not np.iscomplexobj(x):
        work = x.astype(np.float64, copy=False)
        if row_scales is None:
            sos = _design_digital_sos(c, fs, cutoff_scale=1.0)
            y = signal.sosfilt(sos, work, axis=-1)
            if c["compensate_group_delay"]:
                f_ref = _reference_frequency(c, fs, fc)
                tau0 = analog_filter_group_delay(c, f_ref, fs, analog=False, cutoff_scale=1.0)
                pad = max(int(np.ceil(abs(tau0) * fs)) + 64, 64)
                n_fft = sp_fft.next_fast_len(n_samp + pad)
                f_r = np.fft.rfftfreq(n_fft, d=1.0 / fs)
                spec = np.fft.rfft(y, n=n_fft, axis=-1) * np.exp(1j * 2.0 * np.pi * f_r * tau0)[None, :]
                y = np.fft.irfft(spec, n=n_fft, axis=-1)[:, :n_samp]
        else:
            y = np.empty_like(work)
            f_ref = _reference_frequency(c, fs, fc)
            for ch in range(n_ch):
                sc = float(row_scales[ch])
                sos = _design_digital_sos(c, fs, cutoff_scale=sc)
                yc = signal.sosfilt(sos, work[ch])
                if c["compensate_group_delay"]:
                    tau0 = analog_filter_group_delay(c, f_ref, fs, analog=False, cutoff_scale=sc)
                    pad = max(int(np.ceil(abs(tau0) * fs)) + 64, 64)
                    n_fft = sp_fft.next_fast_len(n_samp + pad)
                    f_r = np.fft.rfftfreq(n_fft, d=1.0 / fs)
                    yc = np.fft.irfft(np.fft.rfft(yc, n=n_fft) * np.exp(1j * 2.0 * np.pi * f_r * tau0), n=n_fft)[:n_samp]
                y[ch] = yc
        out_dtype = np.float64 if samples.dtype == np.float64 else np.float32
        res = y.astype(out_dtype, copy=False)
        return res[0] if squeeze else res

    # Complex baseband centred at `fc`: evaluate exact continuous-time H_a(i 2 pi (fc + f_bb))
    # (or digital baseband when fc == 0) with linear-convolution zero-padding.
    work = x.astype(np.complex128, copy=False)
    f_min = max(_min_cutoff_hz(c["cutoff_hz"]), 1.0)
    decay_pad = min(int(np.ceil(8.0 * fs / f_min)), max(n_samp, 8192))
    n_fft = sp_fft.next_fast_len(n_samp + max(decay_pad, 128))
    f_bb = np.fft.fftfreq(n_fft, d=1.0 / fs)
    f_rf = fc + f_bb if fc > 0.0 else f_bb
    analog_mode = fc > 0.0

    def transfer(sc: float) -> np.ndarray:
        if analog_mode:
            h = analog_filter_response(c, f_rf, None, analog=True, cutoff_scale=sc)
        else:
            sos = _design_digital_sos(c, fs, cutoff_scale=sc)
            _, h = signal.sosfreqz(sos, worN=f_bb, fs=fs)
        if c["compensate_group_delay"]:
            f_ref = _reference_frequency(c, fs, fc)
            tau0 = analog_filter_group_delay(c, f_ref, fs if not analog_mode else None,
                                             analog=analog_mode, cutoff_scale=sc)
            h = h * np.exp(1j * 2.0 * np.pi * f_rf * tau0)
        return h

    spec = np.fft.fft(work, n=n_fft, axis=-1)
    if row_scales is None:
        y = np.fft.ifft(spec * transfer(1.0)[None, :], n=n_fft, axis=-1)[:, :n_samp]
    else:
        y = np.empty((n_ch, n_samp), dtype=np.complex128)
        for ch in range(n_ch):
            y[ch] = np.fft.ifft(spec[ch] * transfer(float(row_scales[ch])), n=n_fft)[:n_samp]
    out_dtype = np.complex128 if samples.dtype == np.complex128 else np.complex64
    res = y.astype(out_dtype, copy=False)
    return res[0] if squeeze else res


def analog_filter_metrics(cfg: dict, sample_rate: float, center_frequency: float = 0.0,
                          band_hz: tuple[float, float] | list[float] | None = None) -> dict:
    """Return key performance figures of `cfg`:
    `noise_bandwidth_hz` (integral |H(f)|^2 df), `group_delay_center_s`,
    `group_delay_spread_s` (peak-to-peak across `band_hz`), and `band_edge_droop_db`."""
    c = analog_filter_config(cfg)
    fs = float(sample_rate)
    if c is None:
        bw = fs if center_frequency > 0.0 else 0.5 * fs
        return {
            "noise_bandwidth_hz": float(bw),
            "group_delay_center_s": 0.0,
            "group_delay_spread_s": 0.0,
            "band_edge_droop_db": 0.0,
        }

    analog_mode = _max_cutoff_hz(c["cutoff_hz"]) >= 0.5 * fs
    if analog_mode:
        fc = float(center_frequency)
        f_grid = np.linspace(max(0.0, fc - 0.5 * fs), fc + 0.5 * fs, 32769)
        h_grid = analog_filter_response(c, f_grid, None, analog=True)
    else:
        f_grid = np.linspace(0.0, 0.5 * fs, 32769)
        h_grid = analog_filter_response(c, f_grid, fs, analog=False)
    noise_bw = float(np.trapezoid(np.abs(h_grid) ** 2, f_grid))

    f_ref = _reference_frequency(c, fs, center_frequency, band_hz)
    tg_center = float(analog_filter_group_delay(c, f_ref, None if analog_mode else fs, analog=analog_mode))
    if c["compensate_group_delay"]:
        tg_center_eff = 0.0
    else:
        tg_center_eff = tg_center

    if band_hz is not None:
        b_lo, b_hi = float(band_hz[0]), float(band_hz[1])
    elif c["btype"] == "bandpass":
        b_lo, b_hi = float(c["cutoff_hz"][0]), float(c["cutoff_hz"][1])
    elif c["btype"] == "lowpass":
        b_lo, b_hi = 0.0, 0.8 * float(c["cutoff_hz"])
    else:
        b_lo = max(1.2 * float(c["cutoff_hz"]), 1e-3)
        b_hi = max(b_lo * 1.5, 0.4 * fs)

    f_band = np.linspace(b_lo, b_hi, 2049)
    h_band = analog_filter_response(c, f_band, None if analog_mode else fs, analog=analog_mode)
    tg_band = analog_filter_group_delay(c, f_band, None if analog_mode else fs, analog=analog_mode)
    tg_spread = float(tg_band.max() - tg_band.min())
    mag_db = 20.0 * np.log10(np.maximum(np.abs(h_band), 1e-30))
    droop_db = float(max(mag_db.max() - min(mag_db[0], mag_db[-1]), 0.0))
    return {
        "noise_bandwidth_hz": noise_bw,
        "group_delay_center_s": tg_center_eff,
        "group_delay_uncompensated_s": tg_center,
        "group_delay_spread_s": tg_spread,
        "band_edge_droop_db": droop_db,
    }


def flank_hfm_filter_sensitivity(
    filter_cfg: dict,
    *,
    f_start: float = 4000.0,
    f_stop: float = 6000.0,
    duration: float = 2.0,
    sample_rate: float = 24000.0,
    sound_speed: float = 1500.0,
    row_up_m: Sequence[float] = (-0.75, -0.20, 0.75),
    rc_tolerance_frac: float = 0.05,
) -> dict:
    """Quantify Flank 4-6 kHz 2 s HFM (D-256) matched-filter peak loss, 4 kHz start droop,
    group-delay range bias, and 3-row (`up = (-0.75, -0.20, +0.75)` m) Vernier elevation bias
    from board-to-board RC cutoff tolerance (`ours`; board corner values passed in `filter_cfg`,
    since `hardware.boards.highpass_hz` is `unconfirmed`)."""
    from scipy import fft as sp_fft
    from scipy import signal

    c = analog_filter_config(filter_cfg)
    fs = float(sample_rate)
    fc = 0.5 * (float(f_start) + float(f_stop))
    n_pulse = int(round(float(duration) * fs))
    t = np.arange(n_pulse, dtype=float) / fs

    # Analytic complex-baseband HFM sweep centred at `fc`: instantaneous frequency
    # f_inst(t) = f0 f1 T / ((f1 - f0) (-t) + f0 T) -> exact phase integral:
    f0, f1, dur = float(f_start), float(f_stop), float(duration)
    if abs(f1 - f0) < 1e-6:
        phase_rf = 2.0 * np.pi * f0 * t
    else:
        k_hfm = (f0 - f1) / (f0 * f1 * dur)
        phase_rf = (2.0 * np.pi / k_hfm) * np.log(1.0 + k_hfm * f0 * t)
    taper = signal.windows.tukey(n_pulse, alpha=0.05)
    replica_bb = (taper * np.exp(1j * (phase_rf - 2.0 * np.pi * fc * t))).astype(np.complex128)

    # Zero-pad before and after so causal tail and peak shift are resolved cleanly.
    lead = max(int(round(0.05 * fs)), 256)
    tail = max(int(round(0.08 * fs)), 512)
    buf = np.zeros(lead + n_pulse + tail, dtype=np.complex128)
    buf[lead:lead + n_pulse] = replica_bb

    filtered = apply_analog_filter(None, buf, c, sample_rate=fs, center_frequency=fc) if c is not None else buf.copy()

    def corr_peak(sig: np.ndarray) -> tuple[complex, float]:
        n_c = sp_fft.next_fast_len(len(sig) + n_pulse)
        cc = np.fft.ifft(np.fft.fft(sig, n=n_c) * np.conj(np.fft.fft(replica_bb, n=n_c)))
        # Valid lags around `lead`:
        win_half = min(lead, max(int(round(0.04 * fs)), 64))
        idx0 = lead
        lags = np.arange(idx0 - win_half, idx0 + tail // 2)
        seg = cc[lags]
        mag = np.abs(seg)
        pk = int(np.argmax(mag))
        # Sub-sample quadratic interpolation on log-magnitude (or magnitude) for < 0.01 mm precision
        delta = 0.0
        if 0 < pk < len(mag) - 1:
            y_m, y_0, y_p = float(mag[pk - 1]), float(mag[pk]), float(mag[pk + 1])
            denom = y_m - 2.0 * y_0 + y_p
            if abs(denom) > 1e-30:
                delta = 0.5 * (y_m - y_p) / denom
        # Evaluate exact complex correlation at fractional lag `(lags[pk] + delta)` via DFT sum / phase shift
        lag_exact = float(lags[pk]) + delta
        # Local sinc / phase refinement using spectrum of cc:
        k_bins = np.fft.fftfreq(n_c) * (2.0 * np.pi)
        spec_cc = np.fft.fft(sig, n=n_c) * np.conj(np.fft.fft(replica_bb, n=n_c))
        val = np.sum(spec_cc * np.exp(1j * k_bins * lag_exact)) / n_c
        return complex(val), (lag_exact - float(lead)) / fs

    ideal_val, ideal_dt = corr_peak(buf)
    filt_val, filt_dt = corr_peak(filtered)
    loss_db = float(-20.0 * np.log10(max(abs(filt_val) / max(abs(ideal_val), 1e-30), 1e-30)))
    dt_s = float(filt_dt - ideal_dt)
    range_bias_m = 0.5 * float(sound_speed) * dt_s

    h_start = analog_filter_response(c, np.array([f0]), None, analog=True)[0] if c is not None else 1.0 + 0.0j
    start_droop_db = float(-20.0 * np.log10(max(abs(h_start), 1e-30)))

    # 3-row Vernier elevation sensitivity to RC component tolerance across boards/rows:
    ups = np.asarray(row_up_m, dtype=float)
    n_rows = len(ups)
    tol = float(rc_tolerance_frac)
    if c is not None and tol > 0.0 and n_rows >= 2:
        # Spread RC tolerances symmetrically across rows: [-tol, ..., +tol] -> f_c / (1 +- tol)
        rc_devs = np.linspace(-tol, tol, n_rows)
        scales = 1.0 / (1.0 + rc_devs)
        multi_cfg = {**c, "channel_cutoff_scale": scales}
        stacked = np.tile(buf, (n_rows, 1))
        row_out = apply_analog_filter(None, stacked, multi_cfg, sample_rate=fs, center_frequency=fc)
        # Sample all rows at the filtered beam's common delay lag (`lead + round(filt_dt * fs)`)
        row_peaks = np.array([corr_peak(row_out[r])[0] for r in range(n_rows)])
        rel_phases = np.unwrap(np.angle(row_peaks * np.conj(row_peaks[0])))
        phase_spread_deg = float(np.degrees(rel_phases.max() - rel_phases.min()))
        u_c = ups - ups.mean()
        p_c = rel_phases - rel_phases.mean()
        k0 = 2.0 * np.pi * fc / float(sound_speed)
        sin_el = float(np.dot(u_c, p_c) / max(k0 * float(np.dot(u_c, u_c)), 1e-30))
        elev_bias_deg = float(np.degrees(np.arcsin(np.clip(sin_el, -1.0, 1.0))))
    else:
        phase_spread_deg = 0.0
        elev_bias_deg = 0.0

    return {
        "mf_peak_loss_db": loss_db,
        "start_droop_db": start_droop_db,
        "time_shift_s": dt_s,
        "range_bias_m": range_bias_m,
        "vernier_phase_spread_deg": phase_spread_deg,
        "vernier_elevation_bias_deg": elev_bias_deg,
    }


def impairments_config(source) -> dict | None:
    """Validate and normalise `receive.impairments`. Returns `None` when absent or `enabled: false`."""
    raw = _extract_rx_subblock(source, "impairments")
    if raw is None or raw is False:
        return None
    if not isinstance(raw, dict):
        raise ValueError("receive.impairments must be a mapping")
    unknown = set(raw) - IMPAIRMENTS_KEYS
    if unknown:
        raise ValueError(f"receive.impairments: unknown keys {sorted(unknown)}")
    if not bool(raw.get("enabled", True)):
        return None
    pn = float(raw.get("phase_noise_deg_rms", 0.0))
    lo = float(raw.get("lo_phase_error_deg_rms", 0.0))
    if pn < 0.0 or lo < 0.0:
        raise ValueError("receive.impairments: phase_noise_deg_rms and lo_phase_error_deg_rms must be >= 0")
    iq_g = float(raw.get("iq_gain_imbalance_db", 0.0))
    iq_p = float(raw.get("iq_phase_imbalance_deg", 0.0))
    dc = raw.get("dc_offset", 0.0)
    return {
        "phase_noise_deg_rms": pn,
        "lo_phase_error_deg_rms": lo,
        "iq_gain_imbalance_db": iq_g,
        "iq_phase_imbalance_deg": iq_p,
        "dc_offset": dc,
    }


def iq_image_rejection_db(gain_imbalance_db: float, phase_imbalance_deg: float) -> float:
    """Closed-form quadrature image-rejection ratio IRR in dB (Razavi, RF Microelectronics,
    2nd ed., Sec. 4.4, Eq. 4.35; Valkama et al. 2001 `via secondary`; symmetric branch form `ours`):
    `10 log10((1 + alpha^2 + 2 alpha cos psi) / (1 + alpha^2 - 2 alpha cos psi))`,
    `alpha = 10^(gain_imbalance_db / 20)`, `psi = radians(phase_imbalance_deg)`."""
    alpha = 10.0 ** (float(gain_imbalance_db) / 20.0)
    psi = np.radians(float(phase_imbalance_deg))
    num = 1.0 + alpha * alpha + 2.0 * alpha * float(np.cos(psi))
    den = 1.0 + alpha * alpha - 2.0 * alpha * float(np.cos(psi))
    if den <= 0.0:
        return float("inf")
    return float(10.0 * np.log10(num / den))


def apply_impairments(record: "core.PingRecord | None", samples: np.ndarray, cfg: dict,
                      rng: np.random.Generator | None = None) -> np.ndarray:
    """Apply oscillator phase noise / common-LO phase error, complex-baseband quadrature I/Q
    gain and phase imbalance (`z' = K_1 z + K_2 conj(z)`, Valkama et al. 2001 `via secondary`),
    and DC offset ahead of the ADC (`ours`; a related idea in `NVIDIA/cuRF` v0.1.0, Apache-2.0, read at
    README level only: docs/OPEN_SOURCE.md 3.15)."""
    c = impairments_config(cfg)
    if c is None:
        return samples
    x = np.asarray(samples)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[None, :]
    n_ch, n_samp = x.shape
    is_cplx = np.iscomplexobj(x)

    if not is_cplx and (c["iq_gain_imbalance_db"] != 0.0 or c["iq_phase_imbalance_deg"] != 0.0):
        raise ValueError("receive.impairments: iq_gain_imbalance_db and iq_phase_imbalance_deg require complex baseband samples")

    work = x.astype(np.complex128 if is_cplx else np.float64, copy=True)

    # 1. Oscillator phase perturbations (common-LO per-ping offset + independent phase noise)
    pn_rad = np.radians(c["phase_noise_deg_rms"])
    lo_rad = np.radians(c["lo_phase_error_deg_rms"])
    if pn_rad > 0.0 or lo_rad > 0.0:
        gen = rng if rng is not None else np.random.default_rng(
            0 if record is None else [int(record.metadata.sequence), 0x494D])
        dphi = np.zeros((n_ch, n_samp), dtype=float)
        if lo_rad > 0.0:
            dphi += lo_rad * float(gen.standard_normal())
        if pn_rad > 0.0:
            dphi += pn_rad * gen.standard_normal((n_ch, n_samp))
        if is_cplx:
            work = work * np.exp(1j * dphi)
        else:
            from scipy.signal import hilbert
            work = np.real(hilbert(work, axis=-1) * np.exp(1j * dphi))

    # 2. Quadrature I/Q gain and phase imbalance (symmetric branch gains a_I, a_Q and +-psi/2)
    if is_cplx and (c["iq_gain_imbalance_db"] != 0.0 or c["iq_phase_imbalance_deg"] != 0.0):
        a_i = 10.0 ** (c["iq_gain_imbalance_db"] / 40.0)
        a_q = 10.0 ** (-c["iq_gain_imbalance_db"] / 40.0)
        half_psi = 0.5 * np.radians(c["iq_phase_imbalance_deg"])
        k1 = 0.5 * (a_i * np.exp(-1j * half_psi) + a_q * np.exp(1j * half_psi))
        k2 = 0.5 * (a_i * np.exp(1j * half_psi) - a_q * np.exp(-1j * half_psi))
        work = k1 * work + k2 * np.conj(work)

    # 3. DC offset before ADC quantisation
    dc_raw = c["dc_offset"]
    if dc_raw is not None:
        if is_cplx and isinstance(dc_raw, (list, tuple)) and len(dc_raw) == 2 and not isinstance(dc_raw[0], (list, tuple, complex)):
            # Allow `dc_offset: [dc_i, dc_q]` for 2-component I/Q DC offset unless n_ch == 2 and complex given
            dc_val = complex(float(dc_raw[0]), float(dc_raw[1]))
            work = work + dc_val
        else:
            dc_arr = np.asarray(dc_raw, dtype=np.complex128 if is_cplx else np.float64)
            if np.any(dc_arr != 0):
                if dc_arr.ndim == 0:
                    work = work + dc_arr
                elif dc_arr.shape == (n_ch,):
                    work = work + dc_arr[:, None]
                else:
                    raise ValueError(f"receive.impairments.dc_offset shape {dc_arr.shape} incompatible with {n_ch} channels")

    if is_cplx:
        out_dtype = np.complex128 if samples.dtype == np.complex128 else np.complex64
    else:
        out_dtype = np.float64 if samples.dtype == np.float64 else np.float32
    res = work.astype(out_dtype, copy=False)
    return res[0] if squeeze else res


# --- opt-in per-element array tolerances (`receive.element_errors`) ---------------------------------
#
# Fixed per physical element across a run (independent seeded RNG so other random draws stay
# untouched): gain_db_rms (dB, log-normal amplitude), phase_deg_rms (deg, Gaussian phase), and
# position_m_rms (m, per-axis body-frame Gaussian offset). Values are `ours, unconfirmed` until
# measured on hardware. Position errors perturb the true element lever arms used by synthesis while
# leaving the record's calibration tables neutral so the processor sees nominal geometry.


def element_errors_config(source) -> dict | None:
    """Validate and normalise `receive.element_errors` (`ours`; returns `None` when absent or
    `enabled: false` so default simulation paths stay bit-identical)."""
    raw = _extract_rx_subblock(source, "element_errors")
    if raw is None or raw is False:
        return None
    if not isinstance(raw, dict):
        raise ValueError("receive.element_errors must be a mapping")
    unknown = set(raw) - ELEMENT_ERRORS_KEYS
    if unknown:
        raise ValueError(f"receive.element_errors: unknown keys {sorted(unknown)}")
    if not bool(raw.get("enabled", True)):
        return None
    gain_db = float(raw.get("gain_db_rms", 0.0))
    phase_deg = float(raw.get("phase_deg_rms", 0.0))
    if not np.isfinite(gain_db) or gain_db < 0.0:
        raise ValueError("receive.element_errors.gain_db_rms must be finite and >= 0")
    if not np.isfinite(phase_deg) or phase_deg < 0.0:
        raise ValueError("receive.element_errors.phase_deg_rms must be finite and >= 0")
    pos_raw = raw.get("position_m_rms", 0.0)
    pos_arr = np.asarray(0.0 if pos_raw is None else pos_raw, dtype=float)
    if pos_arr.ndim == 0:
        pos_vec = np.full(3, float(pos_arr), dtype=float)
    elif pos_arr.shape == (3,):
        pos_vec = pos_arr.astype(float)
    else:
        raise ValueError("receive.element_errors.position_m_rms must be a scalar or [sx, sy, sz]")
    if not np.all(np.isfinite(pos_vec)) or np.any(pos_vec < 0.0):
        raise ValueError("receive.element_errors.position_m_rms must be finite and >= 0")
    seed = 0 if raw.get("seed") is None else int(raw["seed"])
    return {
        "gain_db_rms": gain_db,
        "phase_deg_rms": phase_deg,
        "position_m_rms": pos_vec,
        "seed": seed,
    }


def draw_element_errors(n_elements: int, source) -> dict | None:
    """Draw fixed per-element `{gain, phase, position}` errors for `n_elements` using the
    sub-block's own seeded RNG (`None` when disabled or all RMS spreads are zero)."""
    c = element_errors_config(source)
    if c is None:
        return None
    n = int(n_elements)
    pos_std = c["position_m_rms"]
    if c["gain_db_rms"] == 0.0 and c["phase_deg_rms"] == 0.0 and not np.any(pos_std > 0.0):
        return None
    gen = np.random.default_rng([int(c["seed"]), 0x454C4552])
    gain = (10.0 ** (gen.normal(0.0, c["gain_db_rms"], n) / 20.0)
            if c["gain_db_rms"] > 0.0 else np.ones(n, dtype=float))
    phase = (np.radians(gen.normal(0.0, c["phase_deg_rms"], n))
             if c["phase_deg_rms"] > 0.0 else np.zeros(n, dtype=float))
    position = (gen.normal(0.0, 1.0, (n, 3)) * pos_std[None, :]
                if np.any(pos_std > 0.0) else np.zeros((n, 3), dtype=float))
    return {"gain": gain, "phase": phase, "position": position}


def channel_element_errors(record: "core.PingRecord", element_errors: dict | None,
                           channel_errors: dict | None = None) -> dict | None:
    """Slice per-element errors onto `record`'s channels (respecting `mux_groups` via
    `metadata.channel_element`) and combine with any explicit per-channel `channel_errors`."""
    if element_errors is None:
        return channel_errors
    n_ch = int(record.samples.n_channels)
    ch_el = list(record.metadata.channel_element)
    idx = np.asarray(ch_el if len(ch_el) == n_ch else range(n_ch), dtype=np.intp)
    gain = np.asarray(element_errors["gain"], dtype=float)[idx]
    phase = np.asarray(element_errors["phase"], dtype=float)[idx]
    pos = np.asarray(element_errors["position"], dtype=float)[idx]
    if channel_errors is not None:
        if channel_errors.get("gain") is not None:
            gain = gain * np.asarray(channel_errors["gain"], dtype=float)
        if channel_errors.get("phase") is not None:
            phase = phase + np.asarray(channel_errors["phase"], dtype=float)
        if channel_errors.get("position") is not None:
            pos = pos + np.asarray(channel_errors["position"], dtype=float)
    out = {"gain": gain, "phase": phase}
    if np.any(pos != 0.0):
        out["position"] = pos
    return out
