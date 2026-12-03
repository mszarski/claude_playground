"""Beam-space and passive BTR calibration for 16..96+ channel horizontal & flank arrays.

Closes the gap between sparse 1..N hydrophone calibration (`simcal.py`) and full
multi-element horizontal flank arrays (`16..64+` channels, plus arbitrary 2-D/3-D towed
or seafloor arrays such as SWellEx-96 `HLA North` 27-ch, `32`-ch Popoto-sized slice, and
`55`-ch dual-HLA):

1. `read_sio_array`: clean-room streaming reader for Scripps MPL `.sio` / `.sio.gz`
   multi-channel recordings (`struct` + `numpy`, big- or little-endian via `bs == 32677`).
2. `calibrate_flank_beamspace`: active `16..64+` channel flank-array calibration in
   horizontal `[ping, range, bearing]` beam space via `flank.backprojection_map` or
   `flank.farfield_beamform`, fitting NNLS boundary `offset_db`, `ambient_noise.level_db`,
   and azimuthal clutter anisotropy (`beam_spread_db`, `beamspace_rms_residual_db`).
3. `calibrate_passive_array_btr`: frequency-domain `DAS` and diagonally-loaded `MVDR`
   Bearing-Time Records (`BTR`) across true 2-D/3-D element coordinates, multi-tone &
   broadband/DEMON source bearing tracking, rank-K directional interferer projection
   from the M x M cross-spectral matrix, ambient-noise PSD power-law fit, and pairwise
   `sinc(2 f d_ij / c)` coherence across all M(M-1)/2 baselines.

Sources & status:
- Scripps MPL `.sio` binary header & record-interleaved layout: verified directly on
  `J1312340.hla.north.sio.gz` and `J1312340.hla.south.sio.gz` bytes (`confirmed`).
- MVDR Capon beamformer with diagonal loading & rank-K subspace projection:
  Van Trees (2002) *Optimum Array Processing* Ch. 6 (`via secondary`).
- Isotropic 3-D diffuse coherence `sinc(2 f d / c)`: Cron & Sherman (1962), JASA 34 (`via secondary`).
- Azimuthal clutter anisotropy metrics and beam-space NNLS weighting: `ours`.
"""

from __future__ import annotations

import copy
import gzip
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import nnls

from . import _gpusonar as core
from . import flank
from .acoustics import NOMINAL_SOUND_SPEED
from .sim import noise as noise_models
from .simcal import (
    _match_scenario_to_hydrophones,
    _parse_channels,
    _slice_record_channels,
    _to_builtin,
    format_overrides_yaml,
)

_SIO_MAGIC_BS = 32677


# --- Scripps MPL .sio / .sio.gz reader ---------------------------------------------------------

def _open_sio_stream(path: Path):
    """Open `.sio` or `.sio.gz` as a binary stream, checking gzip magic bytes."""
    with open(path, "rb") as probe:
        magic2 = probe.read(2)
    if path.suffix.lower() == ".gz" or magic2 == b"\x1f\x8b":
        return gzip.open(path, "rb")
    return open(path, "rb")


def _read_exact(stream, n_bytes: int) -> bytes:
    """Read up to `n_bytes` across buffered stream chunks, stopping cleanly on truncated EOF/zlib errors."""
    chunks: list[bytes] = []
    rem = int(n_bytes)
    while rem > 0:
        try:
            blk = stream.read(rem)
        except (EOFError, zlib.error, OSError):
            break
        if not blk:
            break
        chunks.append(blk)
        rem -= len(blk)
    return b"".join(chunks)


def read_sio_array(
    path_or_gz: str | Path,
    max_seconds: float | None = 60.0,
    expected_fs: float | None = 1500.0,
    *,
    fs_hz: float | None = None,
) -> tuple[np.ndarray, float, dict]:
    """Clean-room streaming reader for Scripps MPL `.sio` and `.sio.gz` multi-channel files.

    Header record (`rl` bytes): 8 x 32-bit unsigned integers `(id, nr, rl, nc, sl, ftype, np, bs)`
    with endianness verified via `bs == 32677` (`0x7fa5`), followed by optional filename `[32:56]`,
    comment `[56:128]`, UTC start `(year, jday, hour, min, sec)` at `[128:148]`, and float32
    sample rate at byte offset `156`. Data records follow in channel-interleaved rounds of `nc`
    records (`rl // sl` samples/record/channel).

    When `max_seconds` is given, only the compressed prefix needed for that duration is decoded,
    so large `.sio.gz` archives never need full decompression onto disk.
    Returns `(samples_ch_time, fs_hz, meta)` with `samples_ch_time` shape `[nc, n_samples]`.
    """
    path = Path(path_or_gz)
    with _open_sio_stream(path) as stream:
        hdr32 = _read_exact(stream, 32)
        if len(hdr32) < 32:
            raise ValueError(f"{path}: truncated .sio header ({len(hdr32)} bytes)")

        be_words = struct.unpack(">8I", hdr32)
        le_words = struct.unpack("<8I", hdr32)

        if be_words[7] == _SIO_MAGIC_BS:
            endian = ">"
            words = be_words
        elif le_words[7] == _SIO_MAGIC_BS:
            endian = "<"
            words = le_words
        else:
            # Synthetic or stripped header without magic bs=32677: match valid (rl, nc, sl) invariants.
            def _plausible(w):
                _id, _nr, _rl, _nc, _sl, _ft, _np, _bs = w
                return _sl in (2, 4) and 1 <= _nc <= 4096 and _rl >= 32 and (_rl % _sl == 0)

            if _plausible(be_words) and not _plausible(le_words):
                endian = ">"
                words = be_words
            elif _plausible(le_words):
                endian = "<"
                words = le_words
            else:
                raise ValueError(f"{path}: unrecognized .sio header words BE={be_words} LE={le_words}")

        file_id, nr, rl, nc, sl, ftype, np_pts, bs = [int(v) for v in words]
        if rl < 32 or nc <= 0 or sl not in (2, 4) or (rl % sl) != 0:
            raise ValueError(f"{path}: invalid .sio header (nr={nr}, rl={rl}, nc={nc}, sl={sl})")

        rest_len = rl - 32
        hdr_rest = _read_exact(stream, rest_len) if rest_len > 0 else b""
        if len(hdr_rest) < rest_len:
            raise ValueError(f"{path}: truncated .sio header record ({32 + len(hdr_rest)}/{rl} bytes)")
        hdr_full = hdr32 + hdr_rest

        filename = ""
        comment = ""
        timestamp_utc = None
        header_fs_hz = None
        if rl >= 56:
            filename = hdr_full[32:56].split(b"\x00", 1)[0].decode("latin1", errors="replace").strip()
        if rl >= 128:
            comment = hdr_full[56:128].split(b"\x00", 1)[0].decode("latin1", errors="replace").strip()
        if rl >= 148:
            yr, jd, hr, mn, sc = struct.unpack_from(f"{endian}5i", hdr_full, 128)
            if 1900 <= yr <= 2100 and 1 <= jd <= 366 and 0 <= hr <= 23 and 0 <= mn <= 59 and 0 <= sc <= 60:
                timestamp_utc = f"{yr:04d}-J{jd:03d} {hr:02d}:{mn:02d}:{sc:02d}"
        if rl >= 160:
            fs_cand = float(struct.unpack_from(f"{endian}f", hdr_full, 156)[0])
            if np.isfinite(fs_cand) and 10.0 <= fs_cand <= 1.0e6:
                header_fs_hz = fs_cand

        if fs_hz is not None:
            fs_eff = float(fs_hz)
        elif header_fs_hz is not None:
            fs_eff = float(header_fs_hz)
        elif expected_fs is not None:
            fs_eff = float(expected_fs)
        else:
            fs_eff = 1500.0

        if sl == 2:
            sample_dtype = np.dtype(f"{endian}i2")
        else:
            sample_dtype = np.dtype(f"{endian}i4") if ftype == 2 else np.dtype(f"{endian}f4")

        samples_per_rec = rl // sl
        blocks_total = nr // nc if nr > 0 else 0
        total_pts = np_pts if np_pts > 0 else blocks_total * samples_per_rec
        if blocks_total > 0:
            total_pts = min(total_pts, blocks_total * samples_per_rec)

        if max_seconds is not None:
            n_target = min(total_pts, max(1, int(round(float(max_seconds) * fs_eff))))
        else:
            n_target = total_pts

        blocks_needed = max(1, int(np.ceil(n_target / samples_per_rec)))
        if blocks_total > 0:
            blocks_needed = min(blocks_needed, blocks_total)

        block_chunks: list[np.ndarray] = []
        blocks_read = 0
        for _b_idx in range(blocks_needed):
            blk = np.empty((nc, samples_per_rec), dtype=np.float64)
            block_ok = True
            for ch in range(nc):
                rec_bytes = _read_exact(stream, rl)
                if len(rec_bytes) < rl:
                    block_ok = False
                    break
                blk[ch] = np.frombuffer(rec_bytes, dtype=sample_dtype)
            if not block_ok:
                break
            block_chunks.append(blk)
            blocks_read += 1

        if blocks_read == 0:
            raise ValueError(f"{path}: no complete .sio data blocks found")

        n_avail = min(n_target, blocks_read * samples_per_rec)
        out = np.concatenate(block_chunks, axis=1)
        samples = np.ascontiguousarray(out[:, :n_avail])

    meta = {
        "id": file_id,
        "nr": nr,
        "rl": rl,
        "nc": nc,
        "sl": sl,
        "ftype": ftype,
        "np": np_pts,
        "bs": bs,
        "endian": "big" if endian == ">" else "little",
        "dtype": str(sample_dtype),
        "fs_hz": float(fs_eff),
        "header_fs_hz": header_fs_hz,
        "n_samples_read": int(n_avail),
        "duration_s": float(n_avail / fs_eff),
        "blocks_read": int(blocks_read),
        "filename": filename,
        "comment": comment,
        "timestamp_utc": timestamp_utc,
    }
    return samples, float(fs_eff), meta


# --- Active 16..64+ channel flank-array beam-space calibration ---------------------------------

@dataclass
class FlankBeamspaceCalibrationResult:
    """Result of active 16..64+ channel flank-array calibration in horizontal `[range, bearing]` space."""
    boundaries: list
    noise_offset_db: float | None
    noise_constrained: bool
    reference_noise_level_db: float
    fitted_noise_level_db: float | None
    levels: str
    anchor: str | None
    rms_residual_db: float
    beamspace_rms_residual_db: float
    beam_spread_db: float
    sim_beam_spread_db: float
    bearing_rms_residual_db: float
    beam_anisotropy_p90_p10_db: float
    n_channels: int
    n_beams: int
    fov_deg: float
    scenario_overrides: dict
    diagnostics: dict
    ranges: np.ndarray = field(repr=False, default=None)
    bearings_deg: np.ndarray = field(repr=False, default=None)
    observed_db: np.ndarray = field(repr=False, default=None)
    fitted_db: np.ndarray = field(repr=False, default=None)
    parts_db: dict = field(repr=False, default=None)
    observed_beam_db: np.ndarray = field(repr=False, default=None)
    fitted_beam_db: np.ndarray = field(repr=False, default=None)
    observed_map_db: np.ndarray = field(repr=False, default=None)
    fitted_map_db: np.ndarray = field(repr=False, default=None)

    def overrides(self) -> dict:
        return copy.deepcopy(self.scenario_overrides)

    def overrides_yaml(self) -> str:
        return format_overrides_yaml(self.scenario_overrides)

    def report(self) -> str:
        lines = [
            f"flank beam-space ({self.n_channels} ch, {self.n_beams} beams over +/-{0.5 * self.fov_deg:.0f} deg, levels={self.levels}"
            + (f", held: {self.anchor})" if self.anchor else ")"),
            f"range-profile fit: {self.rms_residual_db:.2f} dB RMS, 2-D beam-space RMS: {self.beamspace_rms_residual_db:.2f} dB",
            f"azimuthal clutter anisotropy: obs std {self.beam_spread_db:.2f} dB (P90-P10 {self.beam_anisotropy_p90_p10_db:.2f} dB) "
            f"vs sim {self.sim_beam_spread_db:.2f} dB (bearing RMS {self.bearing_rms_residual_db:.2f} dB)",
        ]
        for b in self.boundaries:
            what = f"boundary at z = {b['boundary_z']:g} m ({b['model']})"
            if b["constrained"]:
                lines.append(f"{what}: move by {b['offset_db']:+.2f} dB (up to {100 * b['share']:.0f}% of profile)")
            else:
                lines.append(f"{what}: unconstrained (at most {100 * b['share']:.0f}% of profile)")
        if self.noise_constrained and self.fitted_noise_level_db is not None:
            lines.append(f"ambient noise: {self.fitted_noise_level_db:.2f} dB re 1 uPa^2/Hz")
        else:
            lines.append("ambient noise: unconstrained")
        return "\n".join(lines)


def _beamform_flank_maps(
    records: list,
    ranges_fine: np.ndarray,
    bearings_rad: np.ndarray,
    bins: int,
    *,
    window: str = "hann",
    beamformer: str = "backprojection",
    backend=core.Backend.Host,
) -> tuple[np.ndarray, np.ndarray]:
    """Form `[bins, n_beams]` mean linear power map and `[bins]` median-over-bearings profile."""
    n_beams = len(bearings_rad)
    n_rf = len(ranges_fine)
    over = max(1, n_rf // int(bins))
    n_use = int(bins) * over
    r_use = ranges_fine[:n_use]

    acc_map = np.zeros((n_use, n_beams), dtype=np.float64)
    for rec in records:
        rc = rec.copy()
        if beamformer == "farfield":
            bm = flank.farfield_beamform(rc, bearings_rad, window=window, backend=backend)
            # Interpolate [n_beams, n_time] onto r_use.
            r_bm = np.asarray(bm.ranges, dtype=np.float64)
            pwr_full = np.abs(bm.data) ** 2
            pwr = np.empty((n_use, n_beams), dtype=np.float64)
            for b_i in range(n_beams):
                pwr[:, b_i] = np.interp(r_use, r_bm, pwr_full[b_i], left=pwr_full[b_i, 0], right=pwr_full[b_i, -1])
        else:
            img = flank.backprojection_map(rc, r_use, bearings_rad, window=window, interp="linear", backend=backend)
            pwr = np.abs(img.image) ** 2
        acc_map += pwr
    acc_map /= max(len(records), 1)
    binned_map = acc_map.reshape(int(bins), over, n_beams).mean(axis=1)
    profile = np.median(binned_map, axis=1)
    return binned_map, profile


def _simulate_flank_beamspace_part(
    cfg: dict,
    ranges_fine: np.ndarray,
    bearings_rad: np.ndarray,
    bins: int,
    pings: int,
    *,
    reverberation: list,
    noise_level_db: float | None,
    window: str,
    beamformer: str,
    backend,
) -> tuple[np.ndarray, np.ndarray]:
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
    return _beamform_flank_maps(
        records, ranges_fine, bearings_rad, bins, window=window, beamformer=beamformer, backend=backend
    )


def calibrate_flank_beamspace(
    records,
    scenario_cfg,
    *,
    n_beams: int = 61,
    fov_deg: float = 120.0,
    r_min_m: float | None = None,
    r_max_m: float | None = None,
    bins: int = 48,
    oversample: int = 3,
    window: str = "hann",
    beamformer: str = "backprojection",
    levels: str = "absolute",
    anchor: str = "noise",
    reference_noise_level_db: float = 50.0,
    pings: int = 2,
    channels=None,
    rx_positions=None,
    backend=core.Backend.Host,
) -> FlankBeamspaceCalibrationResult:
    """Calibrate an active `16..64+` channel flank array in `[range, bearing]` beam space.

    Forms horizontal beams across arbitrary 2-D/3-D `rx_positions`, runs simulated basis terms
    (`bottom`, `surface`, `volume`, and `noise`), solves NNLS for boundary `offset_db` and
    `ambient_noise.level_db`, and evaluates azimuthal clutter anisotropy (`beam_spread_db`).
    """
    from .config import load_scenario_config
    from .sources import make_source

    if isinstance(records, (str, Path)):
        with make_source({"type": "container", "path": str(records)}) as src:
            recs = [r for _, r in zip(range(max(int(pings), 8)), src)]
    else:
        recs = list(records)
    if not recs:
        raise ValueError("calibrate_flank_beamspace: empty records")

    ch_list = _parse_channels(channels)
    rec_meta: dict = {}
    if ch_list is not None and len(ch_list) < recs[0].samples.array.shape[0] and max(ch_list) < recs[0].samples.array.shape[0]:
        recs = [_slice_record_channels(r, ch_list) for r in recs]
        rec_meta["sliced_from_file_channels"] = ch_list

    base_cfg = load_scenario_config(scenario_cfg) if isinstance(scenario_cfg, (str, Path)) else copy.deepcopy(scenario_cfg)
    cfg, slice_info = _match_scenario_to_hydrophones(
        base_cfg,
        records=recs,
        rx_positions=rx_positions,
        channels=channels,
        recording_meta=rec_meta,
    )

    rec0 = recs[0]
    c_spd = float(rec0.environment.sound_speed)
    fs = float(rec0.samples.sample_rate)
    t0 = float(rec0.samples.start_time)
    n_samp = int(rec0.samples.n_samples)
    t_dur = float(rec0.transmit.waveform.duration)

    r_lo_valid = max(0.5 * c_spd * t0 + 1.0, 0.5 * c_spd * t_dur * 1.05, 5.0)
    r_hi_valid = 0.5 * c_spd * max(t0 + (n_samp - 1) / fs - t_dur, t0 + 4.0 / fs) - 1.0
    r_lo = max(r_lo_valid, float(r_min_m)) if r_min_m is not None else r_lo_valid
    r_hi = min(r_hi_valid, float(r_max_m)) if r_max_m is not None else r_hi_valid
    if r_hi <= r_lo:
        r_lo = max(0.5 * c_spd * t0, 1.0)
        r_hi = 0.5 * c_spd * (t0 + (n_samp - 1) / fs)

    n_rf = int(bins) * max(1, int(oversample))
    edges = np.linspace(r_lo, r_hi, int(bins) + 1)
    r_centres = 0.5 * (edges[:-1] + edges[1:])
    step_r = (r_hi - r_lo) / n_rf
    ranges_fine = r_lo + (np.arange(n_rf, dtype=np.float64) + 0.5) * step_r

    bearings_deg = np.linspace(-0.5 * float(fov_deg), 0.5 * float(fov_deg), int(n_beams), dtype=np.float64)
    bearings_rad = np.radians(bearings_deg)

    obs_map, obs_prof = _beamform_flank_maps(
        recs, ranges_fine, bearings_rad, int(bins), window=window, beamformer=beamformer, backend=backend
    )

    # Reject discrete target/ring spikes (>6 dB above 7-bin median) before NNLS fit.
    obs_db_raw = 10.0 * np.log10(np.maximum(obs_prof, 1.0e-300))
    k_med = min(7, len(obs_db_raw) if len(obs_db_raw) % 2 == 1 else max(1, len(obs_db_raw) - 1))
    med_bg = median_filter(obs_db_raw, size=max(1, k_med), mode="nearest")
    fit_ok = (obs_prof > 0.0) & ((obs_db_raw - med_bg) <= 6.0)
    if int(fit_ok.sum()) < max(4, int(0.6 * len(obs_prof))):
        fit_ok = obs_prof > 0.0

    items = list(cfg.get("reverberation") or [])
    part_maps: dict[str, np.ndarray] = {}
    parts: dict[str, np.ndarray] = {}
    for i, item in enumerate(items):
        pmap, pprof = _simulate_flank_beamspace_part(
            cfg,
            ranges_fine,
            bearings_rad,
            int(bins),
            pings,
            reverberation=[item],
            noise_level_db=None,
            window=window,
            beamformer=beamformer,
            backend=backend,
        )
        part_maps[f"boundary:{i}"] = pmap
        parts[f"boundary:{i}"] = pprof

    nmap, nprof = _simulate_flank_beamspace_part(
        cfg,
        ranges_fine,
        bearings_rad,
        int(bins),
        pings,
        reverberation=[],
        noise_level_db=reference_noise_level_db,
        window=window,
        beamformer=beamformer,
        backend=backend,
    )
    part_maps["noise"] = nmap
    parts["noise"] = nprof

    names = list(parts)
    a_mat = np.stack([parts[nm][fit_ok] / obs_prof[fit_ok] for nm in names], axis=1)
    coef, _ = nnls(a_mat, np.ones(int(fit_ok.sum())))

    fitted_prof = sum(cf * parts[nm] for cf, nm in zip(coef, names))
    fitted_map = sum(cf * part_maps[nm] for cf, nm in zip(coef, names))

    share = {nm: float(np.max(cf * parts[nm][fit_ok] / np.maximum(fitted_prof[fit_ok], 1.0e-300))) for cf, nm in zip(coef, names)}
    constrained = {nm: share[nm] >= 0.10 for nm in names}
    gains_db = {nm: (10.0 * np.log10(cf) if cf > 0.0 else -np.inf) for cf, nm in zip(coef, names)}

    held = None
    if levels != "absolute":
        held = anchor if constrained.get(anchor, False) else next((nm for nm in names if constrained[nm]), None)
        if held is None:
            raise ValueError("calibrate_flank_beamspace: no term reaches a tenth of the observed beam-space profile")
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

    rms_1d = float(np.sqrt(np.mean((10.0 * np.log10(np.maximum(fitted_prof[fit_ok], 1.0e-300) / obs_prof[fit_ok])) ** 2)))
    rms_2d = float(
        np.sqrt(
            np.mean(
                (10.0 * np.log10(np.maximum(fitted_map[fit_ok], 1.0e-300) / np.maximum(obs_map[fit_ok], 1.0e-300))) ** 2
            )
        )
    )

    # Azimuthal clutter anisotropy: normalize range-median beam profile around 0 dB.
    obs_beam_rel = np.median(obs_map[fit_ok] / np.maximum(obs_prof[fit_ok, None], 1.0e-300), axis=0)
    fit_beam_rel = np.median(fitted_map[fit_ok] / np.maximum(fitted_prof[fit_ok, None], 1.0e-300), axis=0)
    obs_beam_db = 10.0 * np.log10(np.maximum(obs_beam_rel, 1.0e-300))
    fit_beam_db = 10.0 * np.log10(np.maximum(fit_beam_rel, 1.0e-300))
    obs_beam_db -= float(np.median(obs_beam_db))
    fit_beam_db -= float(np.median(fit_beam_db))

    beam_spread_db = float(np.std(obs_beam_db))
    sim_beam_spread_db = float(np.std(fit_beam_db))
    bearing_rms_db = float(np.sqrt(np.mean((obs_beam_db - fit_beam_db) ** 2)))
    p90_p10_db = float(np.percentile(obs_beam_db, 90) - np.percentile(obs_beam_db, 10))

    boundaries = [
        {
            "boundary_z": float(it["boundary_z"]) if "boundary_z" in it else float(
                0.5 * (it["layer"][0] + it["layer"][1]) if "layer" in it else 0.0
            ),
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

    over: dict = {"reverberation": [{k: v for k, v in b["item"].items()} for b in boundaries]}
    for o_item, b in zip(over["reverberation"], boundaries):
        if b["constrained"]:
            o_item["offset_db"] = float(b["item"].get("offset_db", 0.0) + b["offset_db"])
    if constrained["noise"] and fitted_noise_db is not None:
        over["receiver"] = {"ambient_noise": {"level_db": float(fitted_noise_db)}}
    if slice_info["is_subset"] and cfg.get("sonar_overrides"):
        over["sonar_overrides"] = copy.deepcopy(cfg["sonar_overrides"])

    with np.errstate(divide="ignore"):
        obs_db = 10.0 * np.log10(np.maximum(obs_prof, 1.0e-300))
        fit_db = 10.0 * np.log10(np.maximum(fitted_prof, 1.0e-300))
        parts_db = {nm: 10.0 * np.log10(np.maximum(cf * parts[nm], 1.0e-300)) for cf, nm in zip(coef, names)}
        obs_map_db = 10.0 * np.log10(np.maximum(obs_map, 1.0e-300))
        fit_map_db = 10.0 * np.log10(np.maximum(fitted_map, 1.0e-300))

    diagnostics = {
        "channel_subset": slice_info,
        "beamformer": beamformer,
        "n_beams": int(n_beams),
        "fov_deg": float(fov_deg),
        "beam_spread_db": beam_spread_db,
        "sim_beam_spread_db": sim_beam_spread_db,
        "beam_anisotropy_p90_p10_db": p90_p10_db,
        "bearing_rms_residual_db": bearing_rms_db,
        "beamspace_rms_residual_db": rms_2d,
        "outlier_bins_excluded": int(((obs_prof > 0.0) & (~fit_ok)).sum()),
    }

    return FlankBeamspaceCalibrationResult(
        boundaries=boundaries,
        noise_offset_db=noise_off,
        noise_constrained=bool(constrained["noise"]),
        reference_noise_level_db=float(reference_noise_level_db),
        fitted_noise_level_db=fitted_noise_db,
        levels=levels,
        anchor=held,
        rms_residual_db=rms_1d,
        beamspace_rms_residual_db=rms_2d,
        beam_spread_db=beam_spread_db,
        sim_beam_spread_db=sim_beam_spread_db,
        bearing_rms_residual_db=bearing_rms_db,
        beam_anisotropy_p90_p10_db=p90_p10_db,
        n_channels=slice_info["n_channels_real"],
        n_beams=int(n_beams),
        fov_deg=float(fov_deg),
        scenario_overrides=_to_builtin(over),
        diagnostics=_to_builtin(diagnostics),
        ranges=r_centres,
        bearings_deg=bearings_deg,
        observed_db=obs_db,
        fitted_db=fit_db,
        parts_db=parts_db,
        observed_beam_db=obs_beam_db,
        fitted_beam_db=fit_beam_db,
        observed_map_db=obs_map_db,
        fitted_map_db=fit_map_db,
    )


# --- Passive 8..96+ element 2-D/3-D array BTR & CSM noise/coherence calibration ----------------

@dataclass
class PassiveArrayBtrCalibrationResult:
    """Result of passive 2-D/3-D array BTR, tonal tracking, rank-K projection, and coherence calibration."""
    n_channels: int
    n_pairs: int
    fs_hz: float
    duration_s: float
    sound_speed_m_s: float
    levels: str
    dominant_broadband_bearing_deg: float
    dominant_tonal_bearing_deg: float | None
    dominant_bearing_deg: float
    das_bearing_deg: float
    mvdr_bearing_deg: float
    port_starboard_margin_db: float
    spectral_level_db_1khz: float
    spectral_slope_db_per_decade: float
    level_at_center_freq_db: float
    rms_residual_db: float
    coherence_model: str
    pairwise_coherence_rms_raw: float
    pairwise_coherence_rms_projected: float
    demon_shaft_hz: float | None
    demon_blade_hz: float | None
    detected_tones: list[dict]
    interferer_bearings_deg: list[float]
    scenario_overrides: dict
    diagnostics: dict
    times_s: np.ndarray = field(repr=False, default=None)
    bearings_deg: np.ndarray = field(repr=False, default=None)
    btr_das_bb_db: np.ndarray = field(repr=False, default=None)
    btr_mvdr_bb_db: np.ndarray = field(repr=False, default=None)
    btr_das_tone_db: np.ndarray | None = field(repr=False, default=None)
    btr_mvdr_tone_db: np.ndarray | None = field(repr=False, default=None)
    bearing_track_das_deg: np.ndarray = field(repr=False, default=None)
    bearing_track_mvdr_deg: np.ndarray = field(repr=False, default=None)
    frequencies_hz: np.ndarray = field(repr=False, default=None)
    observed_psd_db: np.ndarray = field(repr=False, default=None)
    ambient_psd_db: np.ndarray = field(repr=False, default=None)
    fitted_psd_db: np.ndarray = field(repr=False, default=None)
    pair_spacings_m: np.ndarray = field(repr=False, default=None)
    pair_coherence_emp: np.ndarray = field(repr=False, default=None)
    pair_coherence_iso: np.ndarray = field(repr=False, default=None)

    def overrides(self) -> dict:
        return copy.deepcopy(self.scenario_overrides)

    def overrides_yaml(self) -> str:
        return format_overrides_yaml(self.scenario_overrides)

    def report(self) -> str:
        lines = [
            f"passive array BTR: {self.n_channels} ch ({self.n_pairs} baselines), fs={self.fs_hz:.1f} Hz, {self.duration_s:.1f} s",
            f"bearing: DAS={self.das_bearing_deg:+.1f} deg, MVDR={self.mvdr_bearing_deg:+.1f} deg "
            f"(broadband={self.dominant_broadband_bearing_deg:+.1f} deg, "
            + (f"tonal={self.dominant_tonal_bearing_deg:+.1f} deg, " if self.dominant_tonal_bearing_deg is not None else "")
            + f"port/stbd ambiguity margin={self.port_starboard_margin_db:+.2f} dB)",
            f"ambient noise (after rank-{len(self.interferer_bearings_deg)} projection): "
            f"{self.spectral_level_db_1khz:.2f} dB re 1 uPa^2/Hz @ 1 kHz, "
            f"slope {self.spectral_slope_db_per_decade:+.2f} dB/dec ({self.rms_residual_db:.2f} dB spectral RMS)",
            f"pairwise sinc(2fd/c) coherence ({self.n_pairs} pairs): raw {self.pairwise_coherence_rms_raw:.3f} -> "
            f"projected {self.pairwise_coherence_rms_projected:.3f} ({self.coherence_model})",
        ]
        if self.detected_tones:
            lines.append(
                "tones tracked: "
                + ", ".join(f"{t['frequency_hz']:.1f} Hz ({t['snr_db']:+.1f} dB)" for t in self.detected_tones[:8])
            )
        return "\n".join(lines)


def _steered_demon_check(
    samples_ch_time: np.ndarray,
    fs_hz: float,
    pos_c: np.ndarray,
    u_vec: np.ndarray,
    sound_speed: float,
    f_band: tuple[float, float],
) -> tuple[float | None, float | None]:
    """Delay-and-sum steer onto `u_vec` and extract dominant shaft/blade DEMON modulation (Hz)."""
    n_samp = samples_ch_time.shape[1]
    if n_samp < int(8 * fs_hz):
        return None, None
    tau = (pos_c @ u_vec) / float(sound_speed)
    n_fft = n_samp
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(fs_hz))
    x_f = np.fft.rfft(samples_ch_time, axis=1)
    # Plane-wave arrival advance +tau -> multiply by exp(-j 2 pi f tau) to align.
    steer = np.exp(-2j * np.pi * freqs[None, :] * tau[:, None])
    beam_f = np.mean(x_f * steer, axis=0)
    bp = (freqs >= max(20.0, f_band[0])) & (freqs <= min(0.48 * fs_hz, f_band[1]))
    if not np.any(bp):
        return None, None
    beam_bp = np.fft.irfft(np.where(bp, beam_f, 0.0), n=n_fft)
    # Decimated square-law envelope at ~50 Hz.
    hop = max(1, int(round(fs_hz / 50.0)))
    n_blocks = len(beam_bp) // hop
    if n_blocks < 64:
        return None, None
    env = (beam_bp[: n_blocks * hop].reshape(n_blocks, hop) ** 2).mean(axis=1)
    env = env / max(float(np.mean(env)), 1.0e-300) - 1.0
    env *= np.hanning(len(env))
    spec = np.abs(np.fft.rfft(env)) ** 2
    df_env = (fs_hz / hop) / len(env)
    f_env = np.arange(len(spec)) * df_env
    band_m = (f_env >= 1.0) & (f_env <= 20.0)
    if not np.any(band_m):
        return None, None
    sub = spec[band_m]
    f_sub = f_env[band_m]
    med = float(np.median(sub))
    if med <= 0.0:
        return None, None
    pk_i = int(np.argmax(sub))
    if sub[pk_i] / med < 6.0:
        return None, None
    blade_hz = float(f_sub[pk_i])
    shaft_hz = float(blade_hz / 4.0) if blade_hz >= 4.0 else blade_hz
    return shaft_hz, blade_hz


def calibrate_passive_array_btr(
    samples_ch_time: np.ndarray,
    fs_hz: float,
    rx_positions_m: np.ndarray,
    sound_speed_m_s: float = 1490.0,
    *,
    bearings_deg: np.ndarray | None = None,
    tone_freqs_hz: list[float] | np.ndarray | None = None,
    f_band: tuple[float, float] | None = None,
    frame_s: float = 6.0,
    hop_s: float = 3.0,
    nfft: int = 2048,
    mvdr_loading: float = 0.05,
    rank_k_interferers: int = 1,
    sensitivity_db: float = 0.0,
    gain_db: float = 0.0,
    levels: str = "relative",
    assumed_source_range_m: float = 2900.0,
    sound_speed_profile: dict | None = None,
    water_depth_m: float | None = None,
    sonar_depth_m: float | None = None,
    range_focus_m: float | None = None,
) -> PassiveArrayBtrCalibrationResult:
    """Form 2-D/3-D DAS & MVDR Bearing-Time Records (BTR), track multi-tone + broadband sources,
    project out rank-K directional interferers from the M x M cross-spectral matrix, and fit
    isotropic ambient noise PSD + pairwise `sinc(2 f d_ij / c)` coherence.

    Coordinates `rx_positions_m` are `[M, 3]` in `(North, East, Down)` metres; `bearings_deg`
    are compass azimuths clockwise from North (`0 = North, +90 = East, +/-180 = South`).
    When `range_focus_m` is set, steering uses spherical wavefront focusing at range `R`
    rather than far-field plane waves.
    """
    x = np.asarray(samples_ch_time, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"samples_ch_time must be [M, N], got {x.shape}")
    pos = np.asarray(rx_positions_m, dtype=np.float64)
    if pos.ndim != 2 or pos.shape != (x.shape[0], 3):
        raise ValueError(f"rx_positions_m must have shape ({x.shape[0]}, 3), got {pos.shape}")
    x = x - np.mean(x, axis=1, keepdims=True)

    m_ch, n_samp = x.shape
    fs = float(fs_hz)
    c_spd = float(sound_speed_m_s)
    duration_s = n_samp / fs
    if m_ch < 2:
        raise ValueError("calibrate_passive_array_btr requires at least 2 channels")

    if bearings_deg is None:
        brg_deg = np.arange(-180.0, 180.0, 1.0, dtype=np.float64)
    else:
        brg_deg = np.asarray(bearings_deg, dtype=np.float64)
    brg_rad = np.radians(brg_deg)
    u_dir = np.column_stack([np.cos(brg_rad), np.sin(brg_rad), np.zeros_like(brg_rad)])  # [B, 3]
    pos_c = pos - np.mean(pos, axis=0, keepdims=True)
    if range_focus_m is not None and float(range_focus_m) > 0.0:
        r_foc = float(range_focus_m)
        src_pts = r_foc * u_dir  # [B, 3]
        tau_mat = (r_foc - np.linalg.norm(src_pts[None, :, :] - pos_c[:, None, :], axis=2)) / c_spd
    else:
        tau_mat = (pos_c @ u_dir.T) / c_spd  # [M, B]

    # Choose effective Welch nfft & frame length within recording duration.
    nfft_eff = min(int(nfft), max(128, 1 << int(np.floor(np.log2(max(n_samp // 8, 128))))))
    hop_w = max(1, nfft_eff // 2)
    win_w = np.hanning(nfft_eff + 1)[:nfft_eff]
    norm_w = fs * float(np.sum(win_w ** 2))
    freqs = np.fft.rfftfreq(nfft_eff, 1.0 / fs)

    if f_band is None:
        f_lo = max(30.0, 2.5 * fs / nfft_eff)
        f_hi = min(650.0, 0.44 * fs) if fs <= 5000.0 else min(0.40 * fs, 6.0e+3)
        f_band = (f_lo, max(f_lo + 20.0, f_hi))

    # Full-recording vectorized Welch CSM [F, M, M].
    starts_all = np.arange(0, max(1, n_samp - nfft_eff + 1), hop_w)
    if len(starts_all) == 0:
        starts_all = np.array([0])
    s_csd = np.zeros((len(freqs), m_ch, m_ch), dtype=np.complex128)
    batch = 64
    for i0 in range(0, len(starts_all), batch):
        st_b = starts_all[i0 : i0 + batch]
        if n_samp < nfft_eff:
            blk = np.zeros((len(st_b), m_ch, nfft_eff), dtype=np.float64)
            blk[:, :, :n_samp] = x[:, :n_samp][None, :, :]
        else:
            idx = st_b[:, None] + np.arange(nfft_eff)[None, :]
            blk = x[:, idx].transpose(1, 0, 2) * win_w[None, None, :]  # [K, M, nfft]
        xf = np.fft.rfft(blk, axis=2)  # [K, M, F]
        s_csd += np.einsum("kaf,kbf->fab", xf, np.conj(xf))
    s_csd *= 2.0 / (len(starts_all) * norm_w)  # one-sided PSD units^2 / Hz

    # Detect narrowband tonal peaks on channel-median spectrum.
    diag_psd = np.maximum(np.real(np.einsum("fcc->fc", s_csd)), 1.0e-300)
    mean_psd = np.mean(diag_psd, axis=1)
    k_bg = min(21, len(mean_psd) if len(mean_psd) % 2 == 1 else max(1, len(mean_psd) - 1))
    bg_psd = median_filter(mean_psd, size=max(3, k_bg), mode="nearest")
    snr_spec_db = 10.0 * np.log10(np.maximum(mean_psd, 1.0e-300) / np.maximum(bg_psd, 1.0e-300))

    f_eval_mask = (freqs >= max(20.0, 2.0 * fs / nfft_eff)) & (freqs <= 0.45 * fs)
    if int(f_eval_mask.sum()) < 4:
        f_eval_mask = freqs > 0.0

    # Build tonal frequency list (caller-supplied or auto-detected).
    detected_tones: list[dict] = []
    if tone_freqs_hz is not None:
        cand_tones = [float(f) for f in tone_freqs_hz if 0.0 < float(f) < 0.49 * fs]
    else:
        hot_idx = np.flatnonzero(f_eval_mask & (snr_spec_db >= 6.0))
        # Deduplicate adjacent bins within 3 Hz.
        cand_tones = []
        order_hot = hot_idx[np.argsort(snr_spec_db[hot_idx])[::-1]]
        for idx_h in order_hot:
            fh = float(freqs[idx_h])
            if all(abs(fh - ft) > max(3.5, 2.0 * fs / nfft_eff) for ft in cand_tones):
                cand_tones.append(fh)
            if len(cand_tones) >= 12:
                break
        cand_tones.sort()

    # Frame-by-frame BTR (broadband + tonal, DAS + MVDR).
    n_frame = min(n_samp, max(2 * nfft_eff, int(round(float(frame_s) * fs))))
    n_hop_f = max(nfft_eff, int(round(float(hop_s) * fs)))
    frame_starts = np.arange(0, max(1, n_samp - n_frame + 1), n_hop_f)
    if len(frame_starts) == 0:
        frame_starts = np.array([0])
    times_s = (frame_starts + 0.5 * n_frame) / fs

    bb_mask = (freqs >= float(f_band[0])) & (freqs <= float(f_band[1]))
    if not np.any(bb_mask):
        bb_mask = f_eval_mask
    bb_idx_all = np.flatnonzero(bb_mask)
    # Sample up to 36 broadband bins evenly for fast DAS/MVDR BTR across 8..96 channels.
    if len(bb_idx_all) > 36:
        bb_idx = bb_idx_all[np.linspace(0, len(bb_idx_all) - 1, 36).astype(int)]
    else:
        bb_idx = bb_idx_all

    tone_bins = []
    for ft in cand_tones:
        k_t = int(np.argmin(np.abs(freqs - ft)))
        # Local peak within +-2 bins
        lo_k, hi_k = max(1, k_t - 2), min(len(freqs), k_t + 3)
        k_pk = lo_k + int(np.argmax(snr_spec_db[lo_k:hi_k]))
        tone_bins.append((ft, k_pk, float(freqs[k_pk]), float(snr_spec_db[k_pk])))

    n_tf = len(frame_starts)
    n_brg = len(brg_deg)
    btr_das_bb = np.zeros((n_tf, n_brg), dtype=np.float64)
    btr_mvdr_bb = np.zeros((n_tf, n_brg), dtype=np.float64)
    btr_das_tone = np.zeros((n_tf, n_brg), dtype=np.float64) if tone_bins else None
    btr_mvdr_tone = np.zeros((n_tf, n_brg), dtype=np.float64) if tone_bins else None

    eye_m = np.eye(m_ch, dtype=np.complex128)
    load_f = max(float(mvdr_loading), 1.0e-4)

    def _beam_frame(r_mat: np.ndarray, fk: float) -> tuple[np.ndarray, np.ndarray]:
        tr_m = max(float(np.real(np.trace(r_mat))) / m_ch, 1.0e-300)
        r_reg = r_mat + (load_f * tr_m) * eye_m
        r_inv = np.linalg.inv(r_reg)
        a_steer = np.exp(1j * 2.0 * np.pi * float(fk) * tau_mat)  # [M, B]
        p_das = np.real(np.sum(np.conj(a_steer) * (r_mat @ a_steer), axis=0)) / (m_ch ** 2)
        p_mvdr = 1.0 / np.maximum(np.real(np.sum(np.conj(a_steer) * (r_inv @ a_steer), axis=0)), 1.0e-300)
        return np.maximum(p_das, 1.0e-300), np.maximum(p_mvdr, 1.0e-300)

    for tf_i, fs0 in enumerate(frame_starts):
        seg_f = x[:, fs0 : fs0 + n_frame]
        st_in = np.arange(0, max(1, seg_f.shape[1] - nfft_eff + 1), hop_w)
        if seg_f.shape[1] < nfft_eff:
            blk = np.zeros((1, m_ch, nfft_eff), dtype=np.float64)
            blk[0, :, : seg_f.shape[1]] = seg_f
        else:
            idx = st_in[:, None] + np.arange(nfft_eff)[None, :]
            blk = seg_f[:, idx].transpose(1, 0, 2) * win_w[None, None, :]
        xf_f = np.fft.rfft(blk, axis=2)  # [K_sub, M, F]
        k_sub = xf_f.shape[0]

        das_acc = np.zeros(n_brg, dtype=np.float64)
        mvdr_acc = np.zeros(n_brg, dtype=np.float64)
        for kf in bb_idx:
            xk = xf_f[:, :, kf].T  # [M, K_sub]
            r_k = (xk @ np.conj(xk).T) / max(k_sub, 1)
            pd, pm = _beam_frame(r_k, float(freqs[kf]))
            das_acc += pd / max(float(np.median(pd)), 1.0e-300)
            mvdr_acc += pm / max(float(np.median(pm)), 1.0e-300)
        btr_das_bb[tf_i] = das_acc / max(len(bb_idx), 1)
        btr_mvdr_bb[tf_i] = mvdr_acc / max(len(bb_idx), 1)

        if tone_bins:
            dt_acc = np.zeros(n_brg, dtype=np.float64)
            mt_acc = np.zeros(n_brg, dtype=np.float64)
            for _ft, k_pk, fk, _snr in tone_bins:
                xk = xf_f[:, :, k_pk].T
                r_k = (xk @ np.conj(xk).T) / max(k_sub, 1)
                pd, pm = _beam_frame(r_k, fk)
                dt_acc += pd / max(float(np.median(pd)), 1.0e-300)
                mt_acc += pm / max(float(np.median(pm)), 1.0e-300)
            btr_das_tone[tf_i] = dt_acc / len(tone_bins)
            btr_mvdr_tone[tf_i] = mt_acc / len(tone_bins)

    btr_das_bb_db = 10.0 * np.log10(np.maximum(btr_das_bb, 1.0e-300))
    btr_mvdr_bb_db = 10.0 * np.log10(np.maximum(btr_mvdr_bb, 1.0e-300))
    btr_das_tone_db = 10.0 * np.log10(np.maximum(btr_das_tone, 1.0e-300)) if btr_das_tone is not None else None
    btr_mvdr_tone_db = 10.0 * np.log10(np.maximum(btr_mvdr_tone, 1.0e-300)) if btr_mvdr_tone is not None else None

    # Dominant broadband & tonal bearings (time-averaged).
    bb_das_mean = btr_das_bb.mean(axis=0)
    bb_mvdr_mean = btr_mvdr_bb.mean(axis=0)
    dom_bb_das = float(brg_deg[int(np.argmax(bb_das_mean))])
    dom_bb_mvdr = float(brg_deg[int(np.argmax(bb_mvdr_mean))])

    dom_tone_das = None
    dom_tone_mvdr = None
    if btr_das_tone is not None and btr_mvdr_tone is not None:
        tone_das_mean = btr_das_tone.mean(axis=0)
        tone_mvdr_mean = btr_mvdr_tone.mean(axis=0)
        dom_tone_das = float(brg_deg[int(np.argmax(tone_das_mean))])
        dom_tone_mvdr = float(brg_deg[int(np.argmax(tone_mvdr_mean))])

    # Choose primary bearing spectrum: tonal if strong (> 3 dB contrast) else broadband.
    bb_contrast = float(np.max(bb_mvdr_mean) / max(np.median(bb_mvdr_mean), 1.0e-300))
    tone_contrast = (
        float(np.max(btr_mvdr_tone.mean(axis=0)) / max(np.median(btr_mvdr_tone.mean(axis=0)), 1.0e-300))
        if btr_mvdr_tone is not None
        else 0.0
    )
    use_tone = bool(btr_mvdr_tone is not None and tone_contrast >= max(2.0, bb_contrast))

    primary_das = btr_das_tone if use_tone else btr_das_bb
    primary_mvdr = btr_mvdr_tone if use_tone else btr_mvdr_bb
    track_das_deg = brg_deg[np.argmax(primary_das, axis=1)]
    track_mvdr_deg = brg_deg[np.argmax(primary_mvdr, axis=1)]

    das_bearing = dom_tone_das if (use_tone and dom_tone_das is not None) else dom_bb_das
    mvdr_bearing = dom_tone_mvdr if (use_tone and dom_tone_mvdr is not None) else dom_bb_mvdr
    dom_bearing = mvdr_bearing

    # Port/starboard ambiguity margin: compare peak vs mirror across principal array axis.
    _, _, vt = np.linalg.svd(pos_c[:, :2], full_matrices=False)
    axis_ang_deg = float(np.degrees(np.arctan2(vt[0, 1], vt[0, 0])))
    mirror_deg = ((2.0 * axis_ang_deg - mvdr_bearing + 180.0) % 360.0) - 180.0
    i_pk = int(np.argmin(np.abs(((brg_deg - mvdr_bearing + 180.0) % 360.0) - 180.0)))
    i_mir = int(np.argmin(np.abs(((brg_deg - mirror_deg + 180.0) % 360.0) - 180.0)))
    ref_spec = (btr_mvdr_tone.mean(axis=0) if use_tone else bb_mvdr_mean)
    port_starboard_margin_db = float(10.0 * np.log10(max(ref_spec[i_pk], 1.0e-300) / max(ref_spec[i_mir], 1.0e-300)))

    # Per-tone bearing & SNR summary from full-recording CSD.
    for ft, k_pk, fk, snr_val in tone_bins:
        r_t = s_csd[k_pk]
        _, pm_t = _beam_frame(r_t, fk)
        detected_tones.append({
            "nominal_hz": float(ft),
            "frequency_hz": float(fk),
            "snr_db": float(snr_val),
            "bearing_deg": float(brg_deg[int(np.argmax(pm_t))]),
        })

    # Rank-K directional interferers for subspace projection.
    interferers_deg: list[float] = []
    if int(rank_k_interferers) > 0:
        spec_work = ref_spec.copy()
        for _ in range(min(int(rank_k_interferers), max(1, m_ch // 3))):
            k_best = int(np.argmax(spec_work))
            b_best = float(brg_deg[k_best])
            if float(spec_work[k_best]) <= 1.2 * float(np.median(ref_spec)) and interferers_deg:
                break
            interferers_deg.append(b_best)
            ang_diff = np.abs(((brg_deg - b_best + 180.0) % 360.0) - 180.0)
            spec_work[ang_diff < 18.0] = 0.0

    # Project out rank-K directional subspace across evaluation frequencies.
    f_fit = freqs[f_eval_mask]
    s_fit = s_csd[f_eval_mask]
    total_psd = np.maximum(np.real(np.einsum("fcc->fc", s_fit)).mean(axis=1), 1.0e-300)
    amb_psd = total_psd.copy()
    s_amb = s_fit.copy()

    dmat = np.linalg.norm(pos_c[:, None, :] - pos_c[None, :, :], axis=2)
    if interferers_deg:
        u_int = np.column_stack([
            np.cos(np.radians(interferers_deg)),
            np.sin(np.radians(interferers_deg)),
            np.zeros(len(interferers_deg)),
        ])
        if range_focus_m is not None and float(range_focus_m) > 0.0:
            r_foc = float(range_focus_m)
            src_int = r_foc * u_int
            tau_int = (r_foc - np.linalg.norm(src_int[None, :, :] - pos_c[:, None, :], axis=2)) / c_spd
        else:
            tau_int = (pos_c @ u_int.T) / c_spd  # [M, K]
        for kf, fk in enumerate(f_fit):
            v_mat = np.exp(1j * 2.0 * np.pi * float(fk) * tau_int)  # [M, K]
            q_mat, _ = np.linalg.qr(v_mat)
            p_sig = q_mat @ np.conj(q_mat).T
            p_perp = eye_m - p_sig
            g_iso = np.sinc(2.0 * float(fk) * dmat / c_spd)
            num = float(np.real(np.trace(p_perp @ s_fit[kf])))
            den = max(float(np.real(np.trace(p_perp @ g_iso))), 0.1 * max(m_ch - len(interferers_deg), 1))
            amb_val = float(np.clip(num / den, 1.0e-300, total_psd[kf]))
            amb_psd[kf] = amb_val
            s_amb[kf] = p_perp @ s_fit[kf] @ p_perp + amb_val * p_sig

    sens_total_db = (float(sensitivity_db) + float(gain_db)) if levels == "absolute" else 0.0
    obs_psd_db = 10.0 * np.log10(np.maximum(total_psd, 1.0e-300)) - sens_total_db
    amb_psd_db = 10.0 * np.log10(np.maximum(amb_psd, 1.0e-300)) - sens_total_db

    # Exclude narrowband tonal spikes before fitting ambient noise log-frequency power law.
    snr_fit_db = snr_spec_db[f_eval_mask]
    quiet_mask = snr_fit_db < 4.5
    if int(quiet_mask.sum()) < max(6, int(0.4 * len(f_fit))):
        quiet_mask = np.ones_like(f_fit, dtype=bool)
    x_log = np.log10(np.maximum(f_fit, 1.0) / 1000.0)
    if float(np.ptp(x_log[quiet_mask])) > 1.0e-3:
        slope_dec, level_1k = np.polyfit(x_log[quiet_mask], amb_psd_db[quiet_mask], 1)
    else:
        slope_dec, level_1k = 0.0, float(np.mean(amb_psd_db[quiet_mask]))
    fitted_psd_db = float(level_1k) + float(slope_dec) * x_log
    spec_rms_db = float(np.sqrt(np.mean((amb_psd_db[quiet_mask] - fitted_psd_db[quiet_mask]) ** 2)))
    f_center = float(np.sqrt(f_band[0] * f_band[1]))
    level_fc_db = float(level_1k) + float(slope_dec) * float(np.log10(max(f_center, 1.0) / 1000.0))

    # Pairwise sinc(2 f d_ij / c) coherence across ALL M(M-1)/2 baselines!
    iu = np.triu_indices(m_ch, 1)
    pair_d = dmat[iu]
    n_pairs = len(pair_d)

    # Evaluate coherence over quiet broadband sub-band (up to 48 bins for speed at M=55..96).
    quiet_idx = np.flatnonzero(quiet_mask)
    if len(quiet_idx) > 48:
        quiet_idx = quiet_idx[np.linspace(0, len(quiet_idx) - 1, 48).astype(int)]
    f_coh = f_fit[quiet_idx]

    def _coh_rms(s_stack: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        sub = s_stack[quiet_idx]
        d_el = np.sqrt(np.maximum(np.real(np.einsum("fcc->fc", sub)), 1.0e-300))
        gamma = sub / (d_el[:, :, None] * d_el[:, None, :])
        g_emp = np.real(gamma[:, iu[0], iu[1]])  # [F_coh, P]
        g_iso = np.sinc(2.0 * f_coh[:, None] * pair_d[None, :] / c_spd)
        rms = float(np.sqrt(np.mean((g_emp - g_iso) ** 2)))
        return rms, g_emp.mean(axis=0), g_iso.mean(axis=0)

    coh_rms_raw, _, _ = _coh_rms(s_fit)
    coh_rms_proj, emp_pair_mean, iso_pair_mean = _coh_rms(s_amb)

    # Check coherence model selection (`isotropic`, `surface`, `independent`) on projected matrix.
    idx_mod = quiet_idx[np.linspace(0, len(quiet_idx) - 1, min(16, len(quiet_idx))).astype(int)]
    cand_rms = {}
    d_sub = np.sqrt(np.maximum(np.real(np.einsum("fcc->fc", s_amb[idx_mod])), 1.0e-300))
    g_sub = s_amb[idx_mod] / (d_sub[:, :, None] * d_sub[:, None, :])
    for cname in ("isotropic", "surface", "independent"):
        errs = []
        for ii, kf in enumerate(idx_mod):
            fk = float(f_fit[kf])
            g_mod = eye_m if cname == "independent" else noise_models.coherence_matrix(cname, pos_c, fk, c_spd)
            errs.append(np.abs(g_sub[ii][iu] - g_mod[iu]) ** 2)
        cand_rms[cname] = float(np.sqrt(np.mean(np.concatenate(errs))))
    best_coh_model = min(cand_rms, key=cand_rms.get)

    # DEMON propeller modulation check on steered beam.
    u_dom = np.array([np.cos(np.radians(dom_bearing)), np.sin(np.radians(dom_bearing)), 0.0], dtype=np.float64)
    demon_shaft, demon_blade = _steered_demon_check(x, fs, pos_c, u_dom, c_spd, f_band)

    # Build valid YAML-1.1 scenario_overrides.
    src_origin = [
        round(float(assumed_source_range_m * u_dom[0]), 2),
        round(float(assumed_source_range_m * u_dom[1]), 2),
        54.0,
    ]
    over: dict = {
        "receiver": {
            "ambient_noise": {
                "level_db": float(level_fc_db),
                "spectral_level_db_1khz": float(level_1k),
                "spectral_slope_db_per_decade": float(slope_dec),
                "coherence": best_coh_model,
            }
        },
        "sources": [
            {
                "label": "calibrated_vessel_and_tones",
                "origin": src_origin,
                "velocity": [0.0, 0.0, 0.0],
                "signal": [
                    {
                        "type": "ship_signature",
                        "speed_kts": 5.0,
                        "length_m": 55.0,
                        "level_offset_db": 0.0,
                    }
                ],
            }
        ],
    }
    if detected_tones:
        over["sources"][0]["signal"].append({
            "type": "tonals",
            "lines": [
                {"frequency": float(t["frequency_hz"]), "level_db": 158.0}
                for t in detected_tones[:8]
            ],
        })

    env_over: dict = {}
    if water_depth_m is not None:
        env_over["water_depth_m"] = float(water_depth_m)
    if sonar_depth_m is not None:
        env_over["reference_depth_m"] = float(sonar_depth_m)
    if sound_speed_profile is not None:
        env_over["profile"] = {
            "depth_m": [float(v) for v in sound_speed_profile["depth_m"]],
            "speed_m_s": [float(v) for v in sound_speed_profile["speed_m_s"]],
        }
    else:
        env_over["sound_speed_m_s"] = float(c_spd)
    if env_over:
        over["environment"] = env_over

    diagnostics = {
        "n_channels": int(m_ch),
        "n_pairs": int(n_pairs),
        "n_welch_blocks": int(len(starts_all)),
        "f_band_hz": [float(f_band[0]), float(f_band[1])],
        "array_principal_axis_deg": axis_ang_deg,
        "port_starboard_margin_db": port_starboard_margin_db,
        "interferer_bearings_deg": interferers_deg,
        "coherence_model_rms": cand_rms,
        "demon_shaft_hz": demon_shaft,
        "demon_blade_hz": demon_blade,
    }

    return PassiveArrayBtrCalibrationResult(
        n_channels=int(m_ch),
        n_pairs=int(n_pairs),
        fs_hz=fs,
        duration_s=duration_s,
        sound_speed_m_s=c_spd,
        levels=str(levels),
        dominant_broadband_bearing_deg=dom_bb_mvdr,
        dominant_tonal_bearing_deg=dom_tone_mvdr,
        dominant_bearing_deg=dom_bearing,
        das_bearing_deg=das_bearing,
        mvdr_bearing_deg=mvdr_bearing,
        port_starboard_margin_db=port_starboard_margin_db,
        spectral_level_db_1khz=float(level_1k),
        spectral_slope_db_per_decade=float(slope_dec),
        level_at_center_freq_db=float(level_fc_db),
        rms_residual_db=spec_rms_db,
        coherence_model=best_coh_model,
        pairwise_coherence_rms_raw=coh_rms_raw,
        pairwise_coherence_rms_projected=coh_rms_proj,
        demon_shaft_hz=demon_shaft,
        demon_blade_hz=demon_blade,
        detected_tones=detected_tones,
        interferer_bearings_deg=interferers_deg,
        scenario_overrides=_to_builtin(over),
        diagnostics=_to_builtin(diagnostics),
        times_s=times_s,
        bearings_deg=brg_deg,
        btr_das_bb_db=btr_das_bb_db,
        btr_mvdr_bb_db=btr_mvdr_bb_db,
        btr_das_tone_db=btr_das_tone_db,
        btr_mvdr_tone_db=btr_mvdr_tone_db,
        bearing_track_das_deg=track_das_deg,
        bearing_track_mvdr_deg=track_mvdr_deg,
        frequencies_hz=f_fit,
        observed_psd_db=obs_psd_db,
        ambient_psd_db=amb_psd_db,
        fitted_psd_db=fitted_psd_db,
        pair_spacings_m=pair_d,
        pair_coherence_emp=emp_pair_mean,
        pair_coherence_iso=iso_pair_mean,
    )
