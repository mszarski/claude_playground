"""A real trial's recording, navigation log and sound-speed cast into ping records (CAL-2, sonar-4g8b).

What a vehicle trial leaves on the data box, and what this module makes of it:

- **Element data.** A multichannel `.wav` (16/24/32-bit PCM or float32; `read_wav`), one `.wav` per board
  (`read_wav_files`: same rate and length, channels concatenated in the order given; no resampling here — the
  boards' clocks are left to the live chain's sync stage through the sidecar's `boards` list), a raw interleaved
  binary dump (`read_raw_pcm`, described by `{dtype: int16_le | int24_le | int32_le | float32_le, header_bytes,
  n_channels}`) or a Scripps `.sio` file (`simcal_array.read_sio_array`). The sidecar is the WAV sidecar of
  docs/RECORD_FORMAT.md ("WAV sidecar"): elements, transmit, ping times and window, static pose, environment.
  Not read here: `.oculus` and `.aris` hold beamformed frames, not element data (use
  `tools/calibrate_sim.py fls --frames` / `simcal.read_oculus_frames`); Simrad EK80 `.raw` and GSFB packet
  captures have no format description in this repository (`unconfirmed`), and `read_daq` refuses them by name
  rather than guess a layout.
- **Navigation** (`load_nav_track`): a vehicle log of 10-100 Hz INS / DVL / depth / sound-speed lines, read
  with the same YAML mapping as the live adapter (python/gpusonar/navadapter.py, configs/nav/*.yaml), so a unit
  needs a mapping, not code. Each ping gets every sample inside `[t_tx, t_tx + window end]` in
  `navigation.ins` (t, position NED, roll/pitch/yaw, velocity NED, attitude rates), `navigation.dvl` (body
  velocity, altitude NaN without bottom lock) and `navigation.depth`, and its `tx_pose` / `rx_pose` are the
  track at the transmit instant, attitude rates included, so a moving recording is processed with its sub-ping
  motion (the record's first-order body model, docs/RECORD_FORMAT.md "geometry/"). Attitude rates are the
  time derivative of the logged (unwrapped) Euler angles when the log has no rate columns (ours).
- **Sound-speed cast** (`ctd_profile`): `depth_m` with `speed_m_s`, or `temperature_c` + `salinity_psu`
  converted by `environment_feeds.seawater_sound_speed` (`teos10_poly` by default), optionally anchored to a
  local sound-speed sensor at the vehicle's depth (`environment_feeds._anchor_profile_at_depth`, the
  `cast_anchor_local` rung), into `environment.profile_depth` / `profile_speed`.
- **Transmit monitor** (`extract_tx_replica`): when the sidecar's `transmit.monitor_channel` names an ADC
  channel looped back from the power amplifier, `[t_tx, t_tx + duration + ringdown_s]` of it becomes the
  record's transmitted pulse (waveform type Arbitrary, `replica` + `replica_sample_rate`, through
  `sim.waveform.build_waveform`, unit peak envelope), optionally through a transducer TVR table; the monitor
  channel is not an element and is dropped from the samples. Whether a given amplifier's monitor output is
  proportional to the radiated pressure is a hardware fact (`unconfirmed` until measured): a TVR table states it.

Nothing here knows a particular vehicle, DAQ or sonar: formats, gains, channel maps and time offsets come
from the sidecar and the navigation mapping.
"""

from __future__ import annotations

import copy
import os

import numpy as np
import yaml

RAW_DTYPES = ("int16_le", "int24_le", "int32_le", "float32_le")
REFUSED_FORMATS = {
    ".oculus": "an Oculus log holds beamformed frames, not element data: use tools/calibrate_sim.py fls --frames",
    ".aris": "an ARIS log holds beamformed frames, not element data: use tools/calibrate_sim.py fls --frames",
    ".raw": "Simrad EK80 .raw: no format description in this repository (unconfirmed); a raw interleaved DAQ dump "
            "is read with --raw-pcm and a {dtype, header_bytes, n_channels} description",
    ".pcap": "GSFB packet capture: no format description in this repository (unconfirmed)",
}


class IngestError(ValueError):
    """The recording, its sidecar or its navigation cannot be put into records without guessing."""


# --- element data --------------------------------------------------------------------------------------------------

def load_yaml(path) -> dict:
    from . import config
    with open(path, encoding="utf-8") as f:
        cfg = yaml.load(f, Loader=config._Loader)  # noqa: S506 (a SafeLoader subclass)
    if not isinstance(cfg, dict):
        raise IngestError(f"{path}: not a YAML mapping")
    return cfg


def read_wav(path) -> tuple[float, np.ndarray, int]:
    """(sample rate, float32 [channels, samples] scaled to +-1 full scale, bits; 0 for float)."""
    from .sources.wav import _load_wav
    rate, data, bits = _load_wav(str(path))
    return float(rate), data, bits


def read_wav_files(paths) -> tuple[float, np.ndarray, int]:
    """Several `.wav` files (one per board) as one channel block, in the order given. Refuses files of different
    rates or lengths: merging clocks is the sync stage's job (sidecar `boards`), not a resampler's here."""
    blocks, rates, bits = [], set(), 0
    for p in paths:
        rate, data, b = read_wav(p)
        blocks.append(data)
        rates.add(rate)
        bits = max(bits, b)
    if len(rates) != 1:
        raise IngestError(f"board files disagree on sample rate: {sorted(rates)}")
    if len({b.shape[1] for b in blocks}) != 1:
        raise IngestError(f"board files disagree on length: {sorted({b.shape[1] for b in blocks})} samples")
    return rates.pop(), np.concatenate(blocks, axis=0), bits


def _raw_layout(dtype: str) -> tuple[int, float]:
    if dtype not in RAW_DTYPES:
        raise IngestError(f"raw dtype {dtype!r}: one of {', '.join(RAW_DTYPES)}")
    return {"int16_le": (2, 2.0 ** 15), "int24_le": (3, 2.0 ** 23), "int32_le": (4, 2.0 ** 31), "float32_le": (4, 1.0)}[dtype]


def read_raw_pcm(path, *, dtype: str, n_channels: int, header_bytes: int = 0) -> np.ndarray:
    """A raw interleaved little-endian dump as float32 [channels, samples], integers scaled to +-1 full scale."""
    width, full = _raw_layout(dtype)
    with open(path, "rb") as f:
        f.seek(int(header_bytes))
        raw = f.read()
    n_channels = int(n_channels)
    frame = width * n_channels
    if n_channels < 1 or len(raw) < frame:
        raise IngestError(f"{path}: no complete frame of {n_channels} channels after {header_bytes} header bytes")
    if len(raw) % frame:
        raise IngestError(f"{path}: {len(raw)} data bytes are not whole frames of {n_channels} x {width} bytes "
                          "(wrong n_channels, dtype or header_bytes?)")
    if dtype == "float32_le":
        x = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    elif dtype == "int24_le":
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v & 0x800000, v - 0x1000000, v)
        x = (v / full).astype(np.float32)
    else:
        x = (np.frombuffer(raw, dtype="<i2" if width == 2 else "<i4").astype(np.float64) / full).astype(np.float32)
    return np.ascontiguousarray(x.reshape(-1, n_channels).T)


def write_raw_pcm(path, audio, *, dtype: str, header_bytes: int = 0) -> None:
    """[channels, samples] in +-1 full scale to a raw interleaved little-endian dump (clipped to the rails)."""
    width, full = _raw_layout(dtype)
    x = np.asarray(audio, dtype=np.float64).T.reshape(-1)
    if dtype == "float32_le":
        data = x.astype("<f4").tobytes()
    else:
        top = full - 1.0
        v = np.clip(np.round(x * full), -full, top).astype(np.int64)
        if dtype == "int24_le":
            v = v & 0xFFFFFF
            data = np.stack([v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF], axis=1).astype(np.uint8).tobytes()
        else:
            data = v.astype("<i2" if width == 2 else "<i4").tobytes()
    with open(path, "wb") as f:
        f.write(b"\0" * int(header_bytes))
        f.write(data)


def _natural_key(path: str):
    """Sort key of a file name with its runs of digits compared as numbers ("b2" < "b10")."""
    import re
    return [(0, int(t), "") if t.isdigit() else (1, 0, t.lower()) for t in re.split(r"(\d+)", os.path.basename(path))]


def read_daq(path, *, raw: dict | None = None, sample_rate: float | None = None) -> tuple[float, np.ndarray, int]:
    """Any element-data file this module reads: (sample rate, [channels, samples] float32 in full scale, bits).
    `raw` describes a raw interleaved dump ({dtype, n_channels, header_bytes}); its sample rate comes from
    `sample_rate` (the sidecar's)."""
    p = str(path)
    if raw is not None:
        if sample_rate is None:
            raise IngestError("a raw dump needs the sample rate (sidecar sample_rate)")
        audio = read_raw_pcm(p, dtype=str(raw["dtype"]), n_channels=int(raw["n_channels"]),
                             header_bytes=int(raw.get("header_bytes", 0)))
        bits = {"int16_le": 16, "int24_le": 24, "int32_le": 32, "float32_le": 0}[str(raw["dtype"])]
        return float(sample_rate), audio, bits
    if os.path.isdir(p):
        # Natural order (board2 before board10; project audit 2026-12: a plain sort put board10 to board12 between
        # board1 and board2 and moved their channels without a word).
        files = sorted((os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(".wav")), key=_natural_key)
        if not files:
            raise IngestError(f"{p}: no .wav files")
        return read_wav_files(files)
    low = p.lower()
    if low.endswith(".wav"):
        return read_wav(p)
    if low.endswith(".sio") or low.endswith(".sio.gz"):
        from .simcal_array import read_sio_array
        data, fs, _meta = read_sio_array(p, max_seconds=None, expected_fs=None)
        data = np.asarray(data, dtype=np.float32)
        return float(fs), data, 0
    ext = os.path.splitext(low)[1]
    if ext in REFUSED_FORMATS:
        raise IngestError(f"{p}: {REFUSED_FORMATS[ext]}")
    raise IngestError(f"{p}: unknown element-data format (wav, a directory of wav, .sio, or a raw dump with a description)")


def ping_times(pings_cfg: dict | None, duration_s: float) -> np.ndarray:
    """Transmit times (s from the first sample) from a sidecar's `pings.times`: a list, or {first, interval[, count]}."""
    spec = (pings_cfg or {}).get("times")
    if spec is None:
        return np.array([0.0])
    if isinstance(spec, dict):
        first, interval = float(spec.get("first", 0.0)), float(spec["interval"])
        count = spec.get("count")
        if count is None:
            count = int(np.floor((duration_s - first) / interval)) + 1
        return first + interval * np.arange(int(count))
    return np.asarray(spec, dtype=float)


def ping_window(pings_cfg: dict | None, times: np.ndarray, duration_s: float) -> tuple[float, float]:
    """(start after transmit, length) of each ping's window, as WavSource takes it."""
    window = (pings_cfg or {}).get("window")
    if window is None:
        interval = float(np.diff(times).min()) if len(times) > 1 else duration_s
        return 0.0, interval
    return float(window[0]), float(window[1])


# --- navigation ----------------------------------------------------------------------------------------------------

class NavTrack:
    """A vehicle navigation log as arrays (time ns since the Unix epoch, NED position, roll/pitch/yaw, NED velocity,
    attitude rates, altitude, bottom lock, sound speed), interpolated linearly between samples."""

    def __init__(self, fixes: list[dict]):
        fixes = [f for f in fixes if "x" in f and "roll" in f]
        if len(fixes) < 2:
            raise IngestError("navigation: fewer than two fixes with both position and attitude")
        fixes.sort(key=lambda f: f["time_ns"])
        self.time_ns = np.array([f["time_ns"] for f in fixes], dtype=np.int64)
        if np.any(np.diff(self.time_ns) <= 0):
            raise IngestError("navigation: repeated time stamps")
        self.t0_ns = int(self.time_ns[0])
        self.t = (self.time_ns - self.t0_ns) * 1e-9
        self.position = np.array([[f["x"], f["y"], f["z"]] for f in fixes], dtype=float)
        self.rpy = np.unwrap(np.array([[f["roll"], f["pitch"], f["yaw"]] for f in fixes], dtype=float), axis=0)
        nan3 = [np.nan] * 3
        self.velocity = np.array([[f["vx"], f["vy"], f["vz"]] if "vx" in f else nan3 for f in fixes], dtype=float)
        if np.all(np.isnan(self.velocity)):
            self.velocity = np.gradient(self.position, self.t, axis=0)       # no velocity in the log: from position (ours)
        self.rates = np.gradient(self.rpy, self.t, axis=0)                   # Euler-angle rates (ours)
        self.altitude = np.array([f.get("altitude", np.nan) for f in fixes], dtype=float)
        self.bottom_lock = np.array([f.get("bottom_lock", np.nan) for f in fixes], dtype=float)
        self.sound_speed = np.array([f.get("sound_speed", np.nan) for f in fixes], dtype=float)

    def __len__(self) -> int:
        return len(self.t)

    @property
    def rate_hz(self) -> float:
        return float(1.0 / np.median(np.diff(self.t)))

    def covers(self, time_ns: int) -> bool:
        return int(self.time_ns[0]) <= int(time_ns) <= int(self.time_ns[-1])

    def at(self, time_ns: int) -> dict:
        """Position, rpy, velocity, rates at `time_ns` (linear between samples; refused outside the log)."""
        if not self.covers(time_ns):
            raise IngestError(f"navigation does not cover {time_ns} ns (log spans {self.time_ns[0]}..{self.time_ns[-1]} ns)")
        s = (int(time_ns) - self.t0_ns) * 1e-9
        out = {}
        for key in ("position", "rpy", "velocity", "rates"):
            arr = getattr(self, key)
            out[key] = tuple(float(np.interp(s, self.t, arr[:, k])) for k in range(3))
        return out

    def inside(self, first_ns: int, last_ns: int) -> np.ndarray:
        return np.nonzero((self.time_ns >= int(first_ns)) & (self.time_ns <= int(last_ns)))[0]


def load_nav_track(path, mapping=None) -> NavTrack:
    """A navigation log (CSV or JSON lines) through a navadapter mapping (a path or a navadapter.Mapping); with no
    mapping, a file of our own datagrams, one JSON object per line (what `tools/nav_adapter.py --out-file` writes)."""
    import json

    from . import navadapter
    with open(path, encoding="utf-8", errors="replace") as f:
        if mapping is None:
            fixes = [json.loads(line) for line in f if line.strip().startswith("{")]
        else:
            if not isinstance(mapping, navadapter.Mapping):
                mapping = navadapter.Mapping.load(mapping)
            fixes = list(mapping.convert_lines(f))
    return NavTrack(fixes)


def nav_summary(track: NavTrack) -> dict:
    """Span, rate and gaps of a navigation log, with no positions or times of day in it."""
    dt = np.diff(track.t)
    return {"fixes": len(track), "span_s": float(track.t[-1]), "rate_hz": track.rate_hz, "max_gap_s": float(dt.max()),
            "velocity_logged": bool(np.all(np.isfinite(track.velocity))), "altitude_fixes": int(np.isfinite(track.altitude).sum()),
            "sound_speed_fixes": int(np.isfinite(track.sound_speed).sum())}


def navigation_for_ping(record, track: NavTrack, window_end_s: float) -> int:
    """Put the track into one record: sub-ping `navigation.ins` / `dvl` / `depth` rows inside
    [t_tx, t_tx + window_end_s] and the pose at t_tx as `tx_pose` and `rx_pose`. Returns the rows given."""
    from . import _gpusonar as core
    t_tx = int(record.transmit.time_ns)
    pose_at = track.at(t_tx)
    pose = core.Pose()
    pose.position, pose.rpy, pose.velocity, pose.rates = (pose_at[k] for k in ("position", "rpy", "velocity", "rates"))
    geo = record.geometry
    geo.tx_pose = pose
    geo.rx_pose = pose
    record.geometry = geo
    idx = track.inside(t_tx, t_tx + int(round(window_end_s * 1e9)))
    ins, dvl, depth = [], [], []
    for i in idx:
        a = core.InsSample()
        a.t = (int(track.time_ns[i]) - t_tx) * 1e-9
        a.position, a.rpy = tuple(track.position[i]), tuple(track.rpy[i])
        a.velocity, a.rates = tuple(track.velocity[i]), tuple(track.rates[i])
        ins.append(a)
        d = core.DepthSample()
        d.t, d.depth = a.t, float(track.position[i, 2])
        depth.append(d)
        q = core.DvlSample()
        q.t = a.t
        q.velocity_body = tuple(float(v) for v in np.asarray(core.rotation_ned(*track.rpy[i])).T @ track.velocity[i])
        lock = track.bottom_lock[i]
        alt = track.altitude[i]
        q.altitude = float(alt) if np.isfinite(alt) and alt > 0.0 and (np.isnan(lock) or lock != 0.0) else float("nan")
        dvl.append(q)
    nav = record.navigation
    nav.ins, nav.dvl, nav.depth = ins, dvl, depth
    record.navigation = nav
    return len(ins)


# --- sound-speed cast ----------------------------------------------------------------------------------------------

def ctd_profile(path, *, equation: str = "teos10_poly", lat_deg: float = 30.0, local_sound_speed: float | None = None,
                anchor_depth_m: float | None = None, decay_m: float = 75.0) -> dict:
    """A cast file (CSV with a header: depth_m and speed_m_s, or depth_m, temperature_c and salinity_psu) as a
    strictly increasing profile {depth_m, speed_m_s, equation, anchored}. With `local_sound_speed` and
    `anchor_depth_m` (the vehicle's own sensor at its depth) the profile is shifted to it there, the shift
    decaying over `decay_m` (environment_feeds' cast_anchor_local rung)."""
    from . import environment_feeds as ef
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float, encoding="utf-8")
    names = set(data.dtype.names or ())
    if "depth_m" not in names:
        raise IngestError(f"{path}: a cast needs a depth_m column")
    z = np.atleast_1d(data["depth_m"]).astype(float)
    if "speed_m_s" in names:
        c, used = np.atleast_1d(data["speed_m_s"]).astype(float), "measured"
    elif {"temperature_c", "salinity_psu"} <= names:
        c = np.asarray(ef.seawater_sound_speed(np.atleast_1d(data["temperature_c"]), np.atleast_1d(data["salinity_psu"]), z,
                                               lat_deg=lat_deg, equation=equation), dtype=float)
        used = equation
    else:
        raise IngestError(f"{path}: a cast needs speed_m_s, or temperature_c and salinity_psu")
    keep = np.isfinite(z) & np.isfinite(c)
    z, c = z[keep], c[keep]
    order = np.argsort(z, kind="stable")
    z, c = z[order], c[order]
    first = np.concatenate([[True], np.diff(z) > 0.0])
    z, c = z[first], c[first]
    if len(z) < 2:
        raise IngestError(f"{path}: fewer than two distinct depths")
    prof = {"depths_m": [float(v) for v in z], "speeds_m_s": [float(v) for v in c]}
    anchored = False
    if local_sound_speed is not None and anchor_depth_m is not None and z[0] <= float(anchor_depth_m) <= z[-1]:
        prof, _offset = ef._anchor_profile_at_depth(prof, local_c_m_s=float(local_sound_speed),
                                                    anchor_depth_m=float(anchor_depth_m), decay_m=float(decay_m))
        anchored = True
    return {"depth_m": list(prof["depths_m"]), "speed_m_s": list(prof["speeds_m_s"]), "equation": used, "anchored": anchored}


# --- transmit monitor ----------------------------------------------------------------------------------------------

def extract_tx_replica(monitor, sample_rate: float, first_sample: int, duration_s: float, *, f_start: float, f_stop: float,
                       ringdown_s: float = 0.0, tvr: dict | None = None) -> dict:
    """The transmitted pulse from a loopback monitor channel, as a `type: sampled, source: samples` waveform
    mapping (`sim.waveform.build_waveform` takes it; peak-normalised there). `tvr`: {frequency_hz: [...], db: [...]}
    multiplies the monitor's spectrum by 10^(db/20) (normalised to 0 dB at the band centre) to turn drive voltage
    into radiated pressure."""
    x = np.asarray(monitor, dtype=np.float64)
    n = int(round((float(duration_s) + float(ringdown_s)) * float(sample_rate))) + 1
    i0 = int(first_sample)
    if i0 < 0 or i0 + n > len(x):
        raise IngestError("the transmit monitor window runs off the recording")
    seg = x[i0:i0 + n] - np.mean(x[i0:i0 + n])
    if tvr is not None:
        f = np.fft.rfftfreq(n, 1.0 / float(sample_rate))
        fc = 0.5 * (float(f_start) + float(f_stop))
        tf, td = np.asarray(tvr["frequency_hz"], dtype=float), np.asarray(tvr["db"], dtype=float)
        gain_db = np.interp(f, tf, td) - float(np.interp(fc, tf, td))
        seg = np.fft.irfft(np.fft.rfft(seg) * 10.0 ** (gain_db / 20.0), n=n)
    if not np.any(seg):
        raise IngestError("the transmit monitor channel is silent in the pulse window")
    seg = seg / float(np.max(np.abs(seg)))
    return {"type": "sampled", "source": "samples", "samples": [float(v) for v in seg], "sample_rate": float(sample_rate),
            "f_start": float(f_start), "f_stop": float(f_stop)}


# --- records -------------------------------------------------------------------------------------------------------

def _wav_source_from_audio(cfg: dict, audio: np.ndarray, rate: float, bits: int, name: str):
    """A sources.wav.WavSource over audio already in memory: the same cutting into pings and the same record fields
    as a WAV with its sidecar (WavSource.__init__ after its file reading; kept in step by test_trial_ingest)."""
    from .sources.wav import SidecarError, WavSource, _element_table, _ping_times
    src = WavSource.__new__(WavSource)
    src._sidecar_path = name
    src._cfg = cfg
    src._rate = float(rate)
    if "sample_rate" in cfg and float(cfg["sample_rate"]) != src._rate:
        raise SidecarError(f"sidecar sample_rate {cfg['sample_rate']} disagrees with the audio ({src._rate})")
    src._audio = np.asarray(audio, dtype=np.float32) * float(cfg.get("scale", 1.0))
    src._bits = int(cfg.get("adc_bits", bits))
    n_channels, n_total = src._audio.shape
    if "elements" not in cfg:
        raise SidecarError("sidecar needs `elements`")
    src._elements = _element_table(cfg["elements"], n_channels)
    if "transmit" not in cfg:
        raise SidecarError("sidecar needs `transmit`")
    pings = cfg.get("pings", {}) or {}
    duration = n_total / src._rate
    src._times = _ping_times(pings.get("times"), duration)
    window = pings.get("window")
    if window is None:
        interval = np.diff(src._times).min() if len(src._times) > 1 else duration
        window = [0.0, float(interval)]
    src._win_start, src._win_len = float(window[0]), float(window[1])
    src._n_win = int(round(src._win_len * src._rate))
    if src._n_win <= 0:
        raise SidecarError("pings.window duration must be positive")
    first = np.round((src._times + src._win_start) * src._rate).astype(np.int64)
    keep = (first >= 0) & (first + src._n_win <= n_total)
    src._dropped = int((~keep).sum())
    src._times = src._times[keep]
    src._first = first[keep]
    return src


def ingest(audio: np.ndarray, sample_rate: float, sidecar: dict, *, bits: int = 0, nav: NavTrack | None = None,
           ctd: dict | None = None, tvr: dict | None = None, name: str = "trial") -> tuple[list, dict]:
    """Ping records from element data and its sidecar, with navigation, cast and transmit replica when given.
    Returns (records, summary)."""
    cfg = copy.deepcopy(sidecar)
    audio = np.asarray(audio, dtype=np.float32)
    tx = dict(cfg.get("transmit") or {})
    monitor_ch = tx.get("monitor_channel")
    monitor = None
    if monitor_ch is not None:
        monitor_ch = int(monitor_ch)
        if not 0 <= monitor_ch < audio.shape[0]:
            raise IngestError(f"transmit.monitor_channel {monitor_ch}: the audio has {audio.shape[0]} channels")
        if cfg.get("boards") and monitor_ch != audio.shape[0] - 1:
            raise IngestError("transmit.monitor_channel must be the last channel when the sidecar lists boards "
                              "(the boards' channel numbers would shift when it is dropped)")
        monitor = audio[monitor_ch].astype(np.float64)
        audio = np.delete(audio, monitor_ch, axis=0)
    src = _wav_source_from_audio(cfg, audio, sample_rate, bits, name)
    summary = {"pings": len(src), "dropped_pings": src.dropped_pings, "channels": int(audio.shape[0]),
               "monitor_channel": monitor_ch, "nav_rows": [], "replica": False, "profile_points": 0}
    wf_cfg = (tx.get("waveform") or {})
    replica_records = []
    records = []
    start_ns = int(cfg.get("recording_start_ns", 0))
    for i in range(len(src)):
        r = src.read(i)
        if monitor is not None:
            from .sim.waveform import build_waveform
            t_tx = float(src._times[i])
            spec = extract_tx_replica(monitor, sample_rate, int(round(t_tx * sample_rate)), float(wf_cfg["duration"]),
                                      f_start=float(wf_cfg["f_start"]), f_stop=float(wf_cfg.get("f_stop", wf_cfg["f_start"])),
                                      ringdown_s=float(tx.get("ringdown_s", 0.0)), tvr=tvr)
            w = r.transmit.waveform
            sl, amp = w.source_level_db, w.amplitude
            build_waveform(spec).to_record(w)
            w.source_level_db, w.amplitude = sl, amp
            t = r.transmit
            t.waveform = w
            r.transmit = t
            replica_records.append(i)
        if nav is not None:
            if not nav.covers(start_ns + int(round(float(src._times[i]) * 1e9))):
                raise IngestError(f"ping {i}: the navigation log does not cover its transmit time "
                                  "(recording_start_ns and the log's time offset_s must be on one clock)")
            end_s = float(src._win_start + src._win_len)
            summary["nav_rows"].append(navigation_for_ping(r, nav, end_s))
        if ctd is not None:
            env = r.environment
            env.profile_depth = [float(v) for v in ctd["depth_m"]]
            env.profile_speed = [float(v) for v in ctd["speed_m_s"]]
            r.environment = env
            summary["profile_points"] = len(ctd["depth_m"])
        records.append(r)
    summary["replica"] = bool(replica_records)
    return records, summary


def write_records(path, records) -> None:
    from . import _gpusonar as core
    w = core.RecordWriter(str(path))
    for r in records:
        w.write(r)
    w.close()
