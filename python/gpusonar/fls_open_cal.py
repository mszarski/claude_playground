"""Clean-room multi-frequency open FLS calibration helpers (Blueprint Subsea Oculus + SoundMetrics ARIS).

Supports:
1. Streaming ZIP extraction for Zenodo `10830407` (`CC0`, Parnum et al. 2024 multi-frequency
   Blueprint Subsea Oculus freshwater pool dataset, `750 kHz`, `1.2 MHz`, `2.1 MHz`, `3.0 MHz`,
   with `10.5 / 19.5 / 100.5 cm` ground-truth targets in `measurements.xlsx`) without downloading
   the `~3.8–7.5 GB` `SRV8.zip` ROV video archive (`User-Agent: curl/8.5.0`).
2. Memory-lean ViewPoint `.oculus` binary scanner (`scan_real_oculus_log`) handling `0x4f53`
   `OculusSimplePingResult` (`msgId == 0x23`) v1 & v2 payloads with uniform ping subsampling.
3. Multi-frequency FLS range-profile background calibration (`simcal.calibrate_fls` in `relative`
   mode, recording uncalibrated vs calibrated `rms_residual_db` + TVG inversion) alongside
   apparent cross-range target extent & SNR across frequencies and ROV pan bearings vs matching
   `gpusonar` freshwater pool FLS target simulations (`measure_fls_target_and_profile`).
4. Heriot-Watt / DFKI `Marine Debris FLS` (`Zenodo 15101686`, `ARIS Explorer 3000`, `3.0 MHz`)
   watertank & `360 deg` turntable contrast/yaw calibration against a `gpusonar` `MeshBVH` scene.

Sources & status (`docs/REFERENCES.md`):
- Parnum et al. (2024), Dryad/Zenodo `10830407` (`CC0`, `confirmed`).
- Blueprint Subsea Oculus packet layout / UW-APL `liboculus` (`BSD-3`, `via secondary`).
- Valdenegro-Toro & Singh et al., Zenodo `15101686`, `arXiv:2108.06800` / `arXiv:2503.22880` (`confirmed`).
- Multi-frequency target broadening, TVG selection & `MeshBVH` tank calibration workflow (`ours`).
"""

from __future__ import annotations

import copy
import gc
import io
import os
import shutil
import struct
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import h5py
import numpy as np

from . import _gpusonar as core
from . import recon, simcal
from .acoustics import NOMINAL_SOUND_SPEED
from .sim import run_scenario

# --- Zenodo Open Dataset URLs & Physical Specifications -------------------------------------------

ZENODO_OCULUS_RECORD_ID = "10830407"
ZENODO_OCULUS_ZIP_URL = (
    "https://zenodo.org/api/records/10830407/files/Data_from_the_Parnum_et_al_2024.zip/content"
)
ZENODO_OCULUS_README_URL = "https://zenodo.org/api/records/10830407/files/README.md/content"

ZENODO_ARIS_RECORD_ID = "15101686"
ZENODO_ARIS_WATERTANK_URL = (
    "https://zenodo.org/api/records/15101686/files/"
    "marine-debris-watertank-classification-96x96.hdf5/content"
)
ZENODO_ARIS_TURNTABLE_URL = (
    "https://zenodo.org/api/records/15101686/files/"
    "marine-debris-turntable-classification-object_classes-platform-96x96.hdf5/content"
)

DEFAULT_CURL_UA = "curl/8.5.0"

# Default subset covering all four frequencies (750 kHz, 1.2 MHz, 2.1 MHz, 3.0 MHz) at two ranges each:
DEFAULT_OCULUS_FILES = (
    "Oculus_20210916_125326.oculus",
    "Oculus_20210916_125430.oculus",
    "Oculus_20210916_125519.oculus",
    "Oculus_20210916_125831.oculus",
    "Oculus_20210916_133243.oculus",
    "Oculus_20210916_133506.oculus",
    "Oculus_20210916_141153.oculus",
    "Oculus_20210916_141252.oculus",
)

OCULUS_TARGET_TRUTH_CM = (10.5, 19.5, 100.5)

# Nominal Blueprint Subsea Oculus beamwidths (fov_az_deg, el_bw_deg, az_bw_deg; via secondary):
OCULUS_BEAMWIDTH_SPECS = {
    750000.0: (130.0, 20.0, 1.0),
    1200000.0: (130.0, 20.0, 0.6),
    2100000.0: (60.0, 12.0, 0.4),
    3000000.0: (40.0, 20.0, 0.4),
}


def oculus_nominal_specs(frequency_hz: float) -> tuple[float, float, float]:
    """Return `(fov_az_deg, el_bw_deg, az_bw_deg)` for the nearest Oculus operating band."""
    f = float(frequency_hz)
    nearest = min(OCULUS_BEAMWIDTH_SPECS, key=lambda k: abs(k - f))
    return OCULUS_BEAMWIDTH_SPECS[nearest]


# --- Streaming ZIP / HTTP Range Extractors --------------------------------------------------------

class _HttpRangeFile(io.RawIOBase):
    """Seekable HTTP Range reader (`User-Agent: curl/8.5.0`) for remote ZIP central directories."""

    def __init__(self, url: str, *, user_agent: str = DEFAULT_CURL_UA, timeout: float = 30.0) -> None:
        self.url = url
        self.user_agent = user_agent
        self.timeout = float(timeout)
        req = urllib.request.Request(url, headers={"User-Agent": user_agent, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            cr = resp.headers.get("Content-Range", "")
            if "/" not in cr:
                raise RuntimeError(f"Server did not honor HTTP Range on {url} (Content-Range={cr!r})")
            self._size = int(cr.split("/")[-1])
        self._pos = 0
        self.bytes_fetched = 1

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = max(0, int(offset))
        elif whence == io.SEEK_CUR:
            self._pos = max(0, self._pos + int(offset))
        elif whence == io.SEEK_END:
            self._pos = max(0, self._size + int(offset))
        else:
            raise ValueError(f"unsupported whence {whence}")
        return self._pos

    def tell(self) -> int:
        return self._pos

    def readinto(self, b) -> int:
        if self._pos >= self._size:
            return 0
        n = min(len(b), self._size - self._pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(
            self.url,
            headers={
                "User-Agent": self.user_agent,
                "Range": f"bytes={self._pos}-{self._pos + n - 1}",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = resp.read()
        m = len(data)
        b[:m] = data
        self._pos += m
        self.bytes_fetched += m
        return m


class _SliceRawIO(io.RawIOBase):
    """Seekable view `[base, base + length)` over an underlying seekable binary stream."""

    def __init__(self, base_stream, offset: int, length: int) -> None:
        self._base = base_stream
        self._start = int(offset)
        self._len = int(length)
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = max(0, int(offset))
        elif whence == io.SEEK_CUR:
            self._pos = max(0, self._pos + int(offset))
        elif whence == io.SEEK_END:
            self._pos = max(0, self._len + int(offset))
        return self._pos

    def tell(self) -> int:
        return self._pos

    def readinto(self, b) -> int:
        if self._pos >= self._len:
            return 0
        n = min(len(b), self._len - self._pos)
        self._base.seek(self._start + self._pos)
        data = self._base.read(n)
        m = len(data)
        b[:m] = data
        self._pos += m
        return m


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def _discard_exact(stream, n: int, chunk_size: int = 262144) -> None:
    rem = int(n)
    while rem > 0:
        got = stream.read(min(rem, chunk_size))
        if not got:
            raise EOFError("unexpected EOF while skipping ZIP entry")
        rem -= len(got)


def stream_extract_zip_entries(
    stream,
    wanted_basenames: Iterable[str],
    out_dir: str | Path,
    *,
    nested_zip_names: Sequence[str] = ("Oculus.zip",),
    skip_entry_substrings: Sequence[str] = ("SR8.zip", "SRV8.zip"),
    chunk_size: int = 262144,
) -> list[Path]:
    """Sequential streaming ZIP local-header extractor with nested `.zip` support and early abort.

    Walks `PK\\x03\\x04` local file headers from `stream` in one forward pass, extracts only entries
    matching `wanted_basenames` (plus nested ZIP archives matching `nested_zip_names` if stored
    uncompressed), skips everything else (never buffering `SR8.zip` / `SRV8.zip`), and closes/stops
    reading `stream` the instant every requested basename has been extracted.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    remaining = {Path(w).name for w in wanted_basenames}
    extracted: list[Path] = []
    if not remaining:
        return extracted

    while remaining:
        sig = _read_exact(stream, 4)
        if len(sig) < 4 or sig != b"PK\x03\x04":
            break
        hdr = _read_exact(stream, 26)
        if len(hdr) < 26:
            break
        _ver, flags, comp_type, _mt, _md, _crc, comp_sz, uncomp_sz, fn_len, ex_len = struct.unpack(
            "<HHHHHIIIHH", hdr
        )
        name_bytes = _read_exact(stream, fn_len)
        extra = _read_exact(stream, ex_len)
        entry_name = name_bytes.decode("utf-8", errors="replace")
        base_name = Path(entry_name).name

        # Handle Zip64 extra field sizes if 0xFFFFFFFF sentinel appears:
        if comp_sz == 0xFFFFFFFF or uncomp_sz == 0xFFFFFFFF:
            pos = 0
            z64_vals = []
            while pos + 4 <= len(extra):
                eid, esz = struct.unpack_from("<HH", extra, pos)
                if eid == 0x0001:
                    eoff = pos + 4
                    if uncomp_sz == 0xFFFFFFFF and eoff + 8 <= pos + 4 + esz:
                        uncomp_sz = struct.unpack_from("<Q", extra, eoff)[0]
                        eoff += 8
                    if comp_sz == 0xFFFFFFFF and eoff + 8 <= pos + 4 + esz:
                        comp_sz = struct.unpack_from("<Q", extra, eoff)[0]
                    break
                pos += 4 + esz
                _ = z64_vals

        if any(sk.lower() in entry_name.lower() for sk in skip_entry_substrings):
            break

        has_data_desc = bool(flags & 0x0008)
        if base_name in nested_zip_names and comp_type == 0:
            # Recurse into stored nested Oculus.zip stream without copying it to disk!
            if comp_sz == 0xFFFFFFFF:
                raise ValueError(f"streaming nested ZIP {entry_name!r} lacks known compressed size")
            nested_stream = _LimitedStream(stream, comp_sz)
            sub = stream_extract_zip_entries(
                nested_stream,
                remaining,
                out_path,
                nested_zip_names=(),
                skip_entry_substrings=skip_entry_substrings,
                chunk_size=chunk_size,
            )
            extracted.extend(sub)
            remaining -= {p.name for p in sub}
            if not remaining:
                break
            # Drain any unconsumed tail of the nested archive if more outer entries remain.
            if nested_stream.remaining > 0:
                _discard_exact(nested_stream, nested_stream.remaining, chunk_size=chunk_size)
            continue

        want_this = base_name in remaining
        if want_this and comp_type in (0, 8) and not has_data_desc:
            dest = out_path / base_name
            if comp_type == 0:
                rem = comp_sz
                with dest.open("wb") as fp:
                    while rem > 0:
                        buf = stream.read(min(rem, chunk_size))
                        if not buf:
                            raise EOFError(f"EOF extracting {base_name}")
                        fp.write(buf)
                        rem -= len(buf)
            else:
                decomp = zlib.decompressobj(-zlib.MAX_WBITS)
                rem = comp_sz
                with dest.open("wb") as fp:
                    while rem > 0:
                        buf = stream.read(min(rem, chunk_size))
                        if not buf:
                            raise EOFError(f"EOF decompressing {base_name}")
                        rem -= len(buf)
                        fp.write(decomp.decompress(buf))
                    fp.write(decomp.flush())
            extracted.append(dest)
            remaining.remove(base_name)
        else:
            if has_data_desc and comp_sz == 0:
                raise ValueError(f"cannot skip entry {entry_name!r} with unknown streaming size")
            _discard_exact(stream, comp_sz, chunk_size=chunk_size)
            if has_data_desc:
                # 12 or 16 byte data descriptor after payload
                peek = _read_exact(stream, 4)
                if peek == b"PK\x07\x08":
                    _read_exact(stream, 12)
                else:
                    _read_exact(stream, 8)

    return extracted


class _LimitedStream:
    """Bounds reads on a sequential stream to `limit` bytes."""

    def __init__(self, stream, limit: int) -> None:
        self._s = stream
        self.remaining = int(limit)

    def read(self, n: int = -1) -> bytes:
        if self.remaining <= 0:
            return b""
        if n < 0 or n > self.remaining:
            n = self.remaining
        data = self._s.read(n)
        self.remaining -= len(data)
        return data


def _local_file_header_payload_offset(base_stream, lh_off: int) -> int:
    base_stream.seek(lh_off)
    hdr = base_stream.read(30)
    if len(hdr) < 30 or hdr[:4] != b"PK\x03\x04":
        raise ValueError(f"invalid local ZIP header at offset {lh_off}")
    fn_len, ex_len = struct.unpack_from("<HH", hdr, 26)
    return lh_off + 30 + fn_len + ex_len


def fetch_zenodo_oculus_subset(
    work_dir: str | Path,
    filenames: Sequence[str] = DEFAULT_OCULUS_FILES,
    *,
    user_agent: str = DEFAULT_CURL_UA,
) -> dict[str, Path]:
    """Fetch only requested `.oculus` logs + `measurements.xlsx` + `README.md` from Zenodo `10830407`.

    Uses HTTP Range requests (`User-Agent: curl/8.5.0`) into `Data_from_the_Parnum_et_al_2024.zip`
    and its `ZIP_STORED` nested `Oculus.zip` archive, never downloading `SRV8.zip` (~3.8 GB).
    Skips any file already present on disk in `work_dir`.
    """
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    needed_oculus = [fn for fn in filenames if not (wdir / fn).is_file()]
    need_xlsx = not (wdir / "measurements.xlsx").is_file()
    need_readme = not (wdir / "README.md").is_file()

    if need_readme:
        req = urllib.request.Request(ZENODO_OCULUS_README_URL, headers={"User-Agent": user_agent})
        with urllib.request.urlopen(req, timeout=30) as resp:
            (wdir / "README.md").write_bytes(resp.read())

    if needed_oculus or need_xlsx:
        raw_http = _HttpRangeFile(ZENODO_OCULUS_ZIP_URL, user_agent=user_agent)
        buf_http = io.BufferedReader(raw_http, buffer_size=65536)
        with zipfile.ZipFile(buf_http) as outer_zf:
            if need_xlsx:
                xlsx_info = next(
                    (i for i in outer_zf.infolist() if i.filename.lower().endswith(".xlsx")), None
                )
                if xlsx_info is not None:
                    try:
                        (wdir / "measurements.xlsx").write_bytes(outer_zf.read(xlsx_info.filename))
                    except NotImplementedError:
                        # Deflate64 (compress_type == 9): stream outer header slice via `unzip` if available.
                        p_off = _local_file_header_payload_offset(buf_http, xlsx_info.header_offset)
                        span = (p_off - xlsx_info.header_offset) + xlsx_info.compress_size + 128
                        buf_http.seek(xlsx_info.header_offset)
                        tmp_zip = wdir / "_xlsx_entry.zip"
                        tmp_zip.write_bytes(buf_http.read(span))
                        try:
                            subprocess.run(
                                ["unzip", "-p", str(tmp_zip)],
                                check=False,
                                stdout=(wdir / "measurements.xlsx").open("wb"),
                                stderr=subprocess.DEVNULL,
                            )
                        finally:
                            tmp_zip.unlink(missing_ok=True)

            if needed_oculus:
                oc_zip_info = next(
                    (i for i in outer_zf.infolist() if i.filename.lower().endswith("oculus.zip")), None
                )
                if oc_zip_info is not None and oc_zip_info.compress_type == 0:
                    oc_start = _local_file_header_payload_offset(buf_http, oc_zip_info.header_offset)
                    oc_slice = io.BufferedReader(
                        _SliceRawIO(buf_http, oc_start, oc_zip_info.compress_size), buffer_size=65536
                    )
                    with zipfile.ZipFile(oc_slice) as oc_zf:
                        by_base = {Path(i.filename).name: i for i in oc_zf.infolist()}
                        for fn in needed_oculus:
                            if fn in by_base:
                                with oc_zf.open(by_base[fn]) as src, (wdir / fn).open("wb") as dst:
                                    shutil.copyfileobj(src, dst, length=262144)
                else:
                    # Sequential streaming fallback that aborts before SRV8.zip
                    req_stream = urllib.request.Request(
                        ZENODO_OCULUS_ZIP_URL, headers={"User-Agent": user_agent}
                    )
                    with urllib.request.urlopen(req_stream, timeout=120) as resp:
                        stream_extract_zip_entries(resp, needed_oculus, wdir)

    return {fn: wdir / fn for fn in filenames if (wdir / fn).is_file()}


def fetch_open_fls_datasets(
    work_dir: str | Path,
    *,
    oculus_files: Sequence[str] = DEFAULT_OCULUS_FILES,
    user_agent: str = DEFAULT_CURL_UA,
) -> dict[str, Path]:
    """Ensure cached or freshly fetched Zenodo `10830407` (Oculus) & `15101686` (ARIS) files exist."""
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    fetch_zenodo_oculus_subset(wdir, oculus_files, user_agent=user_agent)

    for fname, url in (
        ("watertank_96x96.hdf5", ZENODO_ARIS_WATERTANK_URL),
        ("turntable_96x96.hdf5", ZENODO_ARIS_TURNTABLE_URL),
    ):
        dest = wdir / fname
        if not dest.is_file():
            req = urllib.request.Request(url, headers={"User-Agent": user_agent})
            with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as fp:
                shutil.copyfileobj(resp, fp, length=262144)

    return {
        "work_dir": wdir,
        "measurements_xlsx": wdir / "measurements.xlsx",
        "watertank_hdf5": wdir / "watertank_96x96.hdf5",
        "turntable_hdf5": wdir / "turntable_96x96.hdf5",
    }


# --- Real ViewPoint `.oculus` Binary Log Scanner --------------------------------------------------

@dataclass
class OculusLogScan:
    """Subsampled real ViewPoint `.oculus` scan (`OculusSimplePingResult` v1 & v2)."""

    path: str
    frequency_hz: float
    sound_speed_m_s: float
    range_resolution_m: float
    ranges_m: np.ndarray
    r_edges_m: np.ndarray
    bearings_deg: np.ndarray
    bearings_rad: np.ndarray
    intensity: np.ndarray                      # [n_pings, n_ranges, n_beams] linear power
    total_pings_in_file: int
    ping_indices: list[int]
    ping_ids: list[int]
    msg_version: int
    sample_bits: int
    gamma_u8: int
    fov_deg: float
    metadata: dict = field(default_factory=dict)


def _parse_oculus_ping_header(buf: bytes | memoryview, idx: int, n_bytes: int):
    if idx + 16 > n_bytes:
        return None
    oculus_id, _src, _dst, msg_id, msg_ver, payload_size, _spare2 = struct.unpack_from("<HHHHHIH", buf, idx)
    if oculus_id != 0x4F53:
        return None
    low_msg = msg_id & 0x00FF
    if low_msg != 0x23:
        return ("skip", payload_size, low_msg)
    ver = 2 if msg_ver == 2 else 1
    min_hdr = 202 if ver == 2 else 122
    if idx + min_hdr > n_bytes:
        return None

    gamma_u8 = buf[idx + 19]
    flags_u8 = buf[idx + 20]
    fire_sos = struct.unpack_from("<d", buf, idx + 37)[0]
    if ver == 1:
        ping_id, _status, freq, _temp, _press, sos_used, _t_start = struct.unpack_from("<IIddddI", buf, idx + 53)
        data_size_code = buf[idx + 97]
        range_res, n_ranges, n_beams, img_offset, img_size, msg_size = struct.unpack_from("<dHHIII", buf, idx + 98)
        bearing_off = 122
    else:
        ping_id, _status, freq, _temp, _press, _hdg, _pitch, _roll, sos_used, _t_start = struct.unpack_from(
            "<IIdddddddd", buf, idx + 89
        )
        data_size_code = buf[idx + 161]
        range_res, n_ranges, n_beams = struct.unpack_from("<dHH", buf, idx + 162)
        img_offset, img_size, msg_size = struct.unpack_from("<III", buf, idx + 190)
        bearing_off = 202

    bpp = {0: 1, 1: 2, 2: 3, 3: 4}.get(data_size_code)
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
        return None

    expected_plain = n_ranges * n_beams * bpp
    expected_gain = n_ranges * (4 + n_beams * bpp)
    has_row_gain = bool(flags_u8 & 0x04) and img_size == expected_gain
    actual_img_bytes = expected_gain if has_row_gain else expected_plain
    if idx + img_offset + actual_img_bytes > n_bytes:
        return None

    pkt_advance = max(int(msg_size), 16 + int(payload_size), int(img_offset) + actual_img_bytes, min_hdr)
    return {
        "idx": idx,
        "ver": ver,
        "gamma_u8": int(gamma_u8),
        "has_row_gain": has_row_gain,
        "fire_sos": float(fire_sos),
        "sos_used": float(sos_used),
        "ping_id": int(ping_id),
        "freq": float(freq),
        "bpp": bpp,
        "range_res": float(range_res),
        "n_ranges": int(n_ranges),
        "n_beams": int(n_beams),
        "bearing_off": bearing_off,
        "img_offset": int(img_offset),
        "actual_img_bytes": int(actual_img_bytes),
        "pkt_advance": pkt_advance,
    }


def scan_real_oculus_log(
    path: str | Path,
    *,
    max_pings: int | None = 40,
    sample_mode: str = "uniform",
) -> OculusLogScan:
    """Scan a ViewPoint `.oculus` file for `0x4f53` / `msgId == 0x23` (`v1` & `v2`) pings.

    Reads packet headers first and decodes at most `max_pings` selected pings (uniformly strided
    across the ROV pan sweep when `sample_mode="uniform"`, or the first `max_pings` when `"head"`),
    keeping memory consumption well under `100 MB` per log.
    """
    p = Path(path)
    data = p.read_bytes()
    n_bytes = len(data)
    sync_bytes = b"\x53\x4f"

    packet_headers = []
    pos = 0
    while pos <= n_bytes - 16:
        idx = data.find(sync_bytes, pos)
        if idx < 0 or idx > n_bytes - 16:
            break
        parsed = _parse_oculus_ping_header(data, idx, n_bytes)
        if parsed is None:
            pos = idx + 2
            continue
        if isinstance(parsed, tuple) and parsed[0] == "skip":
            _, payload_size, low_msg = parsed
            if 0 < payload_size <= n_bytes - idx - 16 and low_msg in (0x01, 0x15, 0x22, 0x80):
                pos = idx + 16 + payload_size
            else:
                pos = idx + 2
            continue
        packet_headers.append(parsed)
        pos = idx + parsed["pkt_advance"]

    if not packet_headers:
        raise ValueError(f"{p}: no valid Oculus SimplePingResult (0x4f53 / msgId 0x23) pings found")

    total_pings = len(packet_headers)
    if max_pings is not None and total_pings > int(max_pings):
        k_keep = max(1, int(max_pings))
        if sample_mode == "head":
            sel_indices = list(range(k_keep))
        else:
            sel_indices = np.linspace(0, total_pings - 1, k_keep, dtype=int).tolist()
    else:
        sel_indices = list(range(total_pings))

    frames_list: list[np.ndarray] = []
    ping_ids: list[int] = []
    ref_hdr = packet_headers[sel_indices[0]]
    ref_n_ranges = ref_hdr["n_ranges"]
    ref_n_beams = ref_hdr["n_beams"]
    ref_range_res = ref_hdr["range_res"]
    ref_bearings_deg = (
        np.frombuffer(data, dtype="<i2", count=ref_n_beams, offset=ref_hdr["idx"] + ref_hdr["bearing_off"])
        .astype(np.float64)
        * 0.01
    )
    ref_freq = ref_hdr["freq"]
    ref_sos = (
        ref_hdr["sos_used"]
        if 1300.0 <= ref_hdr["sos_used"] <= 1700.0
        else (ref_hdr["fire_sos"] if 1300.0 <= ref_hdr["fire_sos"] <= 1700.0 else NOMINAL_SOUND_SPEED)
    )
    resampled = 0

    mv = memoryview(data)
    for si in sel_indices:
        h = packet_headers[si]
        idx = h["idx"]
        n_r, n_b, bpp = h["n_ranges"], h["n_beams"], h["bpp"]
        raw_buf = mv[idx + h["img_offset"] : idx + h["img_offset"] + h["actual_img_bytes"]]
        row_gains = None
        if h["has_row_gain"]:
            rows_u8 = np.frombuffer(raw_buf, dtype=np.uint8).reshape(n_r, 4 + n_b * bpp)
            row_gains = np.frombuffer(np.ascontiguousarray(rows_u8[:, :4]), dtype="<u4").astype(np.float64)
            pix_bytes = np.ascontiguousarray(rows_u8[:, 4:]).tobytes()
        else:
            pix_bytes = raw_buf

        if bpp == 1:
            amp = np.frombuffer(pix_bytes, dtype=np.uint8).reshape(n_r, n_b).astype(np.float64) / 255.0
        elif bpp == 2:
            amp = np.frombuffer(pix_bytes, dtype="<u2").reshape(n_r, n_b).astype(np.float64) / 65535.0
        elif bpp == 4:
            amp = np.frombuffer(pix_bytes, dtype="<u4").reshape(n_r, n_b).astype(np.float64) / 4294967295.0
        else:
            u8 = np.frombuffer(pix_bytes, dtype=np.uint8).reshape(n_r, n_b, 3).astype(np.uint32)
            amp = (u8[:, :, 0] | (u8[:, :, 1] << 8) | (u8[:, :, 2] << 16)).astype(np.float64) / 16777215.0

        if h["gamma_u8"] not in (0, 255):
            gamma_val = max(h["gamma_u8"] / 255.0, 0.05)
            amp = np.power(np.clip(amp, 0.0, 1.0), 1.0 / gamma_val)

        power = (amp * amp).astype(np.float32)
        if row_gains is not None:
            valid_g = np.where(row_gains > 0.0, row_gains, 1.0)
            power = (power / (valid_g[:, None] / np.median(valid_g))).astype(np.float32)

        if (n_r != ref_n_ranges) or (n_b != ref_n_beams) or abs(h["range_res"] - ref_range_res) > 1e-6:
            bearings_cur = (
                np.frombuffer(data, dtype="<i2", count=n_b, offset=idx + h["bearing_off"]).astype(np.float64)
                * 0.01
            )
            r_cur = (np.arange(n_r, dtype=np.float64) + 0.5) * h["range_res"]
            r_ref = (np.arange(ref_n_ranges, dtype=np.float64) + 0.5) * ref_range_res
            tmp = np.empty((ref_n_ranges, n_b), dtype=np.float32)
            for b_i in range(n_b):
                tmp[:, b_i] = np.interp(r_ref, r_cur, power[:, b_i], left=power[0, b_i], right=power[-1, b_i])
            if n_b != ref_n_beams:
                power_rs = np.empty((ref_n_ranges, ref_n_beams), dtype=np.float32)
                for r_i in range(ref_n_ranges):
                    power_rs[r_i, :] = np.interp(ref_bearings_deg, bearings_cur, tmp[r_i, :])
                power = power_rs
            else:
                power = tmp
            resampled += 1

        frames_list.append(power)
        ping_ids.append(h["ping_id"])

    del mv, data
    gc.collect()

    r_edges = np.arange(ref_n_ranges + 1, dtype=np.float64) * ref_range_res
    r_centres = 0.5 * (r_edges[:-1] + r_edges[1:])
    fov_deg = float(ref_bearings_deg[-1] - ref_bearings_deg[0])
    return OculusLogScan(
        path=str(p),
        frequency_hz=ref_freq,
        sound_speed_m_s=ref_sos,
        range_resolution_m=ref_range_res,
        ranges_m=r_centres,
        r_edges_m=r_edges,
        bearings_deg=ref_bearings_deg,
        bearings_rad=np.radians(ref_bearings_deg),
        intensity=np.stack(frames_list, axis=0),
        total_pings_in_file=total_pings,
        ping_indices=sel_indices,
        ping_ids=ping_ids,
        msg_version=ref_hdr["ver"],
        sample_bits=ref_hdr["bpp"] * 8,
        gamma_u8=ref_hdr["gamma_u8"],
        fov_deg=fov_deg,
        metadata={"resampled_frames": resampled, "sample_mode": sample_mode},
    )


# --- Parnum et al. (2024) Excel Ground-Truth Reader -----------------------------------------------

def _parse_float_list(cell) -> list[float]:
    if cell is None:
        return []
    out = []
    for tok in str(cell).replace(";", ",").split(","):
        t = tok.strip()
        if not t:
            continue
        try:
            v = float(t)
        except ValueError:
            continue
        if v <= -9000.0 or not np.isfinite(v):
            continue
        out.append(v)
    return out


def load_parnum_measurements_xlsx(path: str | Path) -> dict[str, dict]:
    """Read `measurements.xlsx` (Parnum et al. 2024) using pure stdlib `zipfile` + XML."""
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as zf:
        strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("main:si", ns):
                strings.append(
                    "".join(
                        t.text or ""
                        for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
                    )
                )
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        sheets = [(s.attrib["name"], i + 1) for i, s in enumerate(wb.findall(".//main:sheet", ns))]
        meas_idx = next((idx for name, idx in sheets if name.lower() == "measurements"), 1)
        sxml = ET.fromstring(zf.read(f"xl/worksheets/sheet{meas_idx}.xml"))

        rows = []
        for row in sxml.findall(".//main:row", ns):
            rvals = {}
            for c in row.findall("main:c", ns):
                ref = c.attrib.get("r", "")
                col = "".join(ch for ch in ref if ch.isalpha())
                t = c.attrib.get("t", "")
                v = c.find("main:v", ns)
                if v is None or v.text is None:
                    val = None
                elif t == "s":
                    val = strings[int(v.text)]
                else:
                    try:
                        val = float(v.text)
                    except ValueError:
                        val = v.text
                rvals[col] = val
            rows.append(rvals)

    records: dict[str, dict] = {}
    for r in rows[1:]:
        fn = str(r.get("A") or "").strip().strip("'\"")
        if not fn.lower().endswith(".oculus"):
            continue
        def _opt_float(val):
            if val is None:
                return None
            try:
                v = float(val)
                return v if np.isfinite(v) and v > -9000.0 else None
            except (TypeError, ValueError):
                return None

        fval = _opt_float(r.get("D"))
        if fval is None:
            continue
        freq_hz = fval * 1.0e3 if fval > 100.0 else fval * 1.0e6
        records[fn] = {
            "filename": fn,
            "sonar_range_m": _opt_float(r.get("C")),
            "frequency_hz": freq_hz,
            "target_range_m": _opt_float(r.get("E")),
            "medium_19_5cm_center_m": _parse_float_list(r.get("F")),
            "short_10_5cm_center_m": _parse_float_list(r.get("G")),
            "long_100_5cm_center_m": _parse_float_list(r.get("H")),
            "medium_19_5cm_outer_m": _parse_float_list(r.get("I")),
            "medium_19_5cm_outer_deg": _parse_float_list(r.get("J")),
            "short_10_5cm_outer_m": _parse_float_list(r.get("K")),
            "short_10_5cm_outer_deg": _parse_float_list(r.get("L")),
            "long_100_5cm_outer_m": _parse_float_list(r.get("M")),
            "long_100_5cm_outer_deg": _parse_float_list(r.get("N")),
        }
    return records


# --- Multi-Frequency Pool Scenario & Target / Profile Measurement ---------------------------------

def build_oculus_pool_scenario(
    frequency_hz: float,
    *,
    r_min_m: float = 0.8,
    r_max_m: float = 8.0,
    fov_deg: float | None = None,
    el_bw_deg: float | None = None,
    water_depth_m: float = 2.5,
    sonar_depth_m: float = 0.9,
    pitch_down_deg: float = 12.0,
    sound_speed_m_s: float = 1498.03,
    n_elements: int = 32,
) -> dict:
    """Build a freshwater pool FLS scenario matching a Blueprint Subsea Oculus band."""
    nom_fov, nom_el, _nom_az = oculus_nominal_specs(frequency_hz)
    fov = float(fov_deg if fov_deg is not None else nom_fov)
    el_bw = float(el_bw_deg if el_bw_deg is not None else nom_el)
    bw = 80.0e3
    f_start = max(100.0e3, float(frequency_hz) - 0.5 * bw)
    f_stop = float(frequency_hz) + 0.5 * bw
    fs_bb = 120.0e3
    lam = float(sound_speed_m_s) / float(frequency_hz)
    pitch = 0.5 * lam
    el_h = 0.886 * lam / np.radians(el_bw)
    return {
        "name": f"oculus_pool_{int(round(frequency_hz / 1.0e3))}k",
        "sonar": "fls_750k",
        "fidelity": "free_field",
        "sonar_overrides": {
            "nominal_sound_speed": float(sound_speed_m_s),
            "array": {
                "layout": "uniform_line",
                "count": int(n_elements),
                "pitch": float(pitch),
                "axis": [0.0, 1.0, 0.0],
                "boresight": [1.0, 0.0, 0.0],
                "element_width": float(0.9 * pitch),
                "element_height": float(el_h),
            },
            "transmit": {
                "kind": "point",
                "lever_arm": [0.0, 0.0, 0.03],
                "beamwidth_az": float(np.radians(fov)),
                "beamwidth_el": float(np.radians(el_bw)),
                "aperture_height": float(el_h),
                "waveform": {
                    "type": "lfm",
                    "f_start": float(f_start),
                    "f_stop": float(f_stop),
                    "duration": 0.2e-3,
                    "window_alpha": 0.1,
                    "source_level_db_rms": 200.0,
                },
            },
            "receive": {
                "kind": "baseband",
                "sample_rate": float(fs_bb),
                "adc_bits": 16,
                "adc_full_scale": 1.0,
                "sensitivity_db": -190.0,
                "gain_db": 0.0,
                "window": {"range": [float(r_min_m), float(r_max_m)]},
                "tvg": None,
            },
        },
        "environment": {
            "base": "pool_20c_fresh",
            "water_depth_m": float(water_depth_m),
            "absorption": "francois_garrison",
            "wind_speed_m_s": 0.5,
        },
        "platform": {
            "position": [0.0, 0.0, float(sonar_depth_m)],
            "rpy": [0.0, float(-np.radians(pitch_down_deg)), 0.0],
            "velocity": [0.0, 0.0, 0.0],
        },
        "pings": {"count": 1, "interval": 0.1},
        "scene": [],
        "reverberation": [
            {"boundary_z": float(water_depth_m), "model": "lambert", "mu_db": -22.0},
            {"boundary_z": 0.0, "model": "chapman_harris"},
        ],
        "receiver": {"adc": False, "ambient_noise": {"level_db": 55.0}},
        "seed": 42,
    }


def measure_target_clusters_in_frames(
    frames: np.ndarray,
    ranges_m: np.ndarray,
    bearings_deg: np.ndarray,
    target_range_m: float,
    *,
    range_half_window_m: float = 0.45,
    snr_threshold_db: float = 10.0,
    max_target_width_m: float = 1.45,
    center_limit_deg: float = 15.0,
    outer_min_deg: float = 20.0,
) -> dict:
    """Measure apparent `-6 dB` cross-range extent (m) & SNR (dB) across ROV pan bearings."""
    r = np.asarray(ranges_m, dtype=np.float64)
    b = np.asarray(bearings_deg, dtype=np.float64)
    db_step = float(np.median(np.abs(np.diff(b))))
    rmask = (r >= max(0.25, float(target_range_m) - float(range_half_window_m))) & (
        r <= min(float(r[-1]), float(target_range_m) + float(range_half_window_m))
    )
    if not np.any(rmask):
        raise ValueError(f"target_range_m={target_range_m} outside frame range [{r[0]}, {r[-1]}]")
    sub = np.asarray(frames[:, rmask, :], dtype=np.float64)

    ctr_w, ctr_snr, out_w, out_snr, all_w, all_snr = [], [], [], [], [], []
    for p_i in range(sub.shape[0]):
        bg = max(float(np.median(sub[p_i])), 1.0e-12)
        prof_b = sub[p_i].max(axis=0)
        snr_b = 10.0 * np.log10(np.maximum(prof_b, 1.0e-12) / bg)
        above = np.where(snr_b >= float(snr_threshold_db))[0]
        if len(above) == 0:
            continue
        splits = np.where(np.diff(above) > 2)[0] + 1
        for g in np.split(above, splits):
            if len(g) < 2:
                continue
            pk = float(prof_b[g].max())
            pk_snr = float(snr_b[g].max())
            b_ctr = float(b[g[int(np.argmax(prof_b[g]))]])
            hi = g[prof_b[g] >= max(0.25 * pk, 4.0 * bg)]
            if len(hi) == 0:
                continue
            ang_span = float((hi[-1] - hi[0] + 1) * db_step)
            w_m = float(2.0 * float(target_range_m) * np.sin(np.radians(0.5 * ang_span)))
            if w_m > float(max_target_width_m):
                continue
            all_w.append(w_m)
            all_snr.append(pk_snr)
            if abs(b_ctr) <= float(center_limit_deg):
                ctr_w.append(w_m)
                ctr_snr.append(pk_snr)
            elif abs(b_ctr) >= float(outer_min_deg):
                out_w.append(w_m)
                out_snr.append(pk_snr)

    def _stats(vals):
        if not vals:
            return None
        return float(np.median(vals))

    return {
        "target_range_m": float(target_range_m),
        "n_detections_total": len(all_w),
        "n_detections_center": len(ctr_w),
        "n_detections_outer": len(out_w),
        "center_width_m": _stats(ctr_w),
        "center_snr_db": _stats(ctr_snr),
        "outer_width_m": _stats(out_w),
        "outer_snr_db": _stats(out_snr),
        "overall_width_m": _stats(all_w),
        "overall_snr_db": _stats(all_snr),
    }


def simulate_fls_target_extent_and_snr(
    frequency_hz: float,
    target_length_m: float,
    target_range_m: float,
    pan_deg: float,
    *,
    fov_deg: float | None = None,
    az_bw_deg: float | None = None,
    sound_speed_m_s: float = 1498.03,
    n_elements: int = 96,
    noise_level_db: float = 48.0,
    backend=core.Backend.Host,
) -> dict:
    """Simulate a freshwater pool FLS target bar in `gpusonar` and measure `-6 dB` width & SNR."""
    nom_fov, nom_el, nom_az = oculus_nominal_specs(frequency_hz)
    fov = float(fov_deg if fov_deg is not None else nom_fov)
    az_bw = float(az_bw_deg if az_bw_deg is not None else nom_az)
    lam = float(sound_speed_m_s) / float(frequency_hz)
    L_arr = 0.886 * lam / np.radians(az_bw)
    pitch = L_arr / max(int(n_elements) - 1, 1)

    b_rad = np.radians(float(pan_deg))
    x_c = float(target_range_m) * np.cos(b_rad)
    y_c = float(target_range_m) * np.sin(b_rad)
    tx_v, ty_v = -np.sin(b_rad), np.cos(b_rad)
    start = [float(x_c - 0.5 * target_length_m * tx_v), float(y_c - 0.5 * target_length_m * ty_v), 1.0]
    end = [float(x_c + 0.5 * target_length_m * tx_v), float(y_c + 0.5 * target_length_m * ty_v), 1.0]

    bw = 80.0e3
    cfg = {
        "name": f"oculus_sim_tgt_{int(round(frequency_hz / 1.0e3))}k",
        "sonar": "fls_750k",
        "fidelity": "free_field",
        "sonar_overrides": {
            "nominal_sound_speed": float(sound_speed_m_s),
            "array": {
                "layout": "uniform_line",
                "count": int(n_elements),
                "pitch": float(pitch),
                "axis": [0.0, 1.0, 0.0],
                "boresight": [1.0, 0.0, 0.0],
                "element_width": float(0.8 * min(pitch, 0.5 * lam)),
                "element_height": 0.01,
            },
            "transmit": {
                "kind": "point",
                "lever_arm": [0.0, 0.0, 0.0],
                "beamwidth_az": float(np.radians(fov)),
                "beamwidth_el": float(np.radians(nom_el)),
                "aperture_height": 0.01,
                "waveform": {
                    "type": "lfm",
                    "f_start": float(frequency_hz - 0.5 * bw),
                    "f_stop": float(frequency_hz + 0.5 * bw),
                    "duration": 0.2e-3,
                    "window_alpha": 0.1,
                    "source_level_db_rms": 200.0,
                },
            },
            "receive": {
                "kind": "baseband",
                "sample_rate": 160.0e3,
                "adc_bits": 16,
                "adc_full_scale": 1.0,
                "sensitivity_db": -190.0,
                "gain_db": 0.0,
                "window": {"range": [max(0.4, float(target_range_m) - 1.0), float(target_range_m) + 1.0]},
                "tvg": None,
            },
        },
        "environment": {
            "base": "pool_20c_fresh",
            "water_depth_m": 2.5,
            "absorption": "francois_garrison",
        },
        "platform": {"position": [0.0, 0.0, 1.0], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
        "pings": {"count": 2, "interval": 0.1},
        "scene": [
            {
                "type": "cylinder",
                "label": "target_bar",
                "start": start,
                "end": end,
                "radius": 0.025,
                "density": 8000.0,
                "mu_db": -10.0,
            }
        ],
        "reverberation": [],
        "receiver": {"adc": False, "ambient_noise": {"level_db": float(noise_level_db)}},
        "seed": 17,
    }
    recs = run_scenario(cfg, backend=backend).records
    r_grid = np.linspace(float(target_range_m) - 0.35, float(target_range_m) + 0.35, 71)
    b_grid_deg = np.linspace(float(pan_deg) - 15.0, float(pan_deg) + 15.0, 301)
    pwr_acc = np.zeros((len(r_grid), len(b_grid_deg)), dtype=np.float64)
    for rec in recs:
        img = recon.fan_image(
            [rec], r_grid, np.radians(b_grid_deg), interp="linear", window="hann", backend=backend
        )
        pwr_acc += np.abs(img.image) ** 2
    pwr = pwr_acc / len(recs)
    prof_b = pwr.max(axis=0)
    pk = float(prof_b.max())
    bg = max(float(np.median(pwr[:, :30])), 1.0e-30)
    snr_db = float(10.0 * np.log10(max(pk, 1.0e-30) / bg))
    above = b_grid_deg[prof_b >= 0.25 * pk]
    width_m = float(2.0 * float(target_range_m) * np.sin(np.radians(0.5 * (above[-1] - above[0]))))
    return {
        "frequency_hz": float(frequency_hz),
        "target_length_m": float(target_length_m),
        "target_range_m": float(target_range_m),
        "pan_deg": float(pan_deg),
        "apparent_width_m": width_m,
        "snr_db": snr_db,
    }


def measure_fls_target_and_profile(
    scan: OculusLogScan,
    *,
    target_range_m: float | None = None,
    undo_tvg_spreading: float | None = None,
    r_min_m: float | None = None,
    bins: int = 36,
    pings_sim: int = 2,
    anchor: str = "boundary:0",
    scenario_cfg: dict | None = None,
    compare_sim: bool = True,
    backend=core.Backend.Host,
) -> dict:
    """Calibrate an Oculus log's range profile (`simcal.calibrate_fls`) & measure target extent/SNR.

    Records both uncalibrated (default scenario shifted by overall relative gain) and calibrated
    `rms_residual_db` alongside apparent cross-range width & SNR across pan bearings.
    """
    r_max = float(scan.ranges_m[-1])
    if r_min_m is None:
        r_min = max(0.8, min(1.8, 0.22 * r_max))
    else:
        r_min = float(r_min_m)
    rmask = scan.ranges_m >= r_min
    if np.sum(rmask) < 12:
        rmask = scan.ranges_m >= float(scan.ranges_m[0])
        r_min = float(scan.ranges_m[0])

    r_obs = scan.ranges_m[rmask]
    # Subsample bearings by 4x for rapid median range-profile calibration:
    b_stride = max(1, len(scan.bearings_rad) // 64)
    frames_sub = scan.intensity[:, rmask, ::b_stride]
    b_sub = scan.bearings_rad[::b_stride]

    cfg = copy.deepcopy(scenario_cfg) if scenario_cfg is not None else build_oculus_pool_scenario(
        scan.frequency_hz,
        r_min_m=r_min,
        r_max_m=float(r_obs[-1]),
        fov_deg=scan.fov_deg,
        sound_speed_m_s=scan.sound_speed_m_s,
    )

    tvg_candidates = [float(undo_tvg_spreading)] if undo_tvg_spreading is not None else [0.0, 20.0, 40.0]
    best = None
    for tvg in tvg_candidates:
        obs = simcal.observe_tvg_corrected_frames(
            frames_sub,
            r_obs,
            bearings_rad=b_sub,
            input_scale="linear",
            undo_tvg_spreading=tvg,
            levels="relative",
            bins=bins,
        )
        cal = simcal.calibrate_fls(obs, cfg, anchor=anchor, pings=pings_sim, backend=backend)
        if best is None or cal.fit_rms_db < best[1].fit_rms_db:
            best = (tvg, cal, obs)

    best_tvg, cal, obs = best

    # Compute uncalibrated RMS against default scenario (offsets = 0, relative shift in dB):
    recs_uncal = run_scenario(cfg, backend=backend).records
    step = (obs.ranges[-1] - obs.ranges[0]) / max(len(obs.ranges) - 1, 1) / 8.0
    if step <= 0.0:
        step = 0.05
    r_fine = np.maximum(obs.ranges[0] - 3.5 * step + step * np.arange(len(obs.ranges) * 8), 0.05)
    uncal_prof = simcal.observe_records(
        recs_uncal, r_fine, obs.bearings, bins=len(obs.ranges), backend=backend
    ).profile
    uncal_db = 10.0 * np.log10(np.maximum(uncal_prof, 1.0e-30))
    shift_db = float(np.mean(cal.observed_db - uncal_db))
    uncal_shifted_db = uncal_db + shift_db
    uncalibrated_rms_db = float(np.sqrt(np.mean((cal.observed_db - uncal_shifted_db) ** 2)))

    # Target extent & SNR measurement
    if target_range_m is None:
        # Infer target range from strongest non-nearfield peak in the frame stack:
        far_m = scan.ranges_m >= max(1.0, 0.35 * r_max)
        r_far = scan.ranges_m[far_m]
        p98 = np.percentile(scan.intensity[:, far_m, :], 98, axis=(0, 2))
        target_range_eff = float(r_far[int(np.argmax(p98))])
    else:
        target_range_eff = float(target_range_m)

    real_target_metrics = measure_target_clusters_in_frames(
        scan.intensity, scan.ranges_m, scan.bearings_deg, target_range_eff
    )

    sim_targets = {}
    if compare_sim:
        outer_pan = 36.0 if scan.fov_deg >= 100.0 else max(12.0, 0.4 * scan.fov_deg)
        sim_targets = {
            "short_10_5cm_center": simulate_fls_target_extent_and_snr(
                scan.frequency_hz, 0.105, target_range_eff, 0.0,
                fov_deg=scan.fov_deg, sound_speed_m_s=scan.sound_speed_m_s, backend=backend,
            ),
            "short_10_5cm_outer": simulate_fls_target_extent_and_snr(
                scan.frequency_hz, 0.105, target_range_eff, outer_pan,
                fov_deg=scan.fov_deg, sound_speed_m_s=scan.sound_speed_m_s, backend=backend,
            ),
            "medium_19_5cm_center": simulate_fls_target_extent_and_snr(
                scan.frequency_hz, 0.195, target_range_eff, 0.0,
                fov_deg=scan.fov_deg, sound_speed_m_s=scan.sound_speed_m_s, backend=backend,
            ),
            "long_100_5cm_center": simulate_fls_target_extent_and_snr(
                scan.frequency_hz, 1.005, target_range_eff, 0.0,
                fov_deg=scan.fov_deg, sound_speed_m_s=scan.sound_speed_m_s, backend=backend,
            ),
        }

    return {
        "filename": Path(scan.path).name,
        "frequency_hz": float(scan.frequency_hz),
        "sound_speed_m_s": float(scan.sound_speed_m_s),
        "range_resolution_m": float(scan.range_resolution_m),
        "fov_deg": float(scan.fov_deg),
        "total_pings_in_file": int(scan.total_pings_in_file),
        "pings_analyzed": int(scan.intensity.shape[0]),
        "undo_tvg_spreading": float(best_tvg),
        "uncalibrated_rms_db": uncalibrated_rms_db,
        "calibrated_rms_db": float(cal.fit_rms_db),
        "rms_improvement_db": float(uncalibrated_rms_db - cal.fit_rms_db),
        "noise_level_db_rel": (
            float(cal.reference_noise_level_db + cal.noise_offset_db)
            if cal.noise_constrained and cal.noise_offset_db is not None
            else None
        ),
        "boundaries": [
            {
                "model": b["model"],
                "boundary_z": float(b["boundary_z"]),
                "offset_db": float(b["offset_db"]),
                "share": float(b["share"]),
                "constrained": bool(b["constrained"]),
            }
            for b in cal.boundaries
        ],
        "estimated_bottom_onset_m": cal.estimated_bottom_onset_m,
        "expected_bottom_onset_m": cal.expected_bottom_onset_m,
        "geometry_warning": cal.geometry_warning,
        "overrides": cal.overrides(),
        "range_profile": {
            "ranges_m": [float(v) for v in cal.ranges],
            "observed_db": [float(v) for v in cal.observed_db],
            "uncalibrated_db": [float(v) for v in uncal_shifted_db],
            "calibrated_db": [float(v) for v in cal.fitted_db],
        },
        "real_target_metrics": real_target_metrics,
        "sim_target_comparison": sim_targets,
    }


# --- SoundMetrics ARIS 3.0 MHz Watertank & Turntable Calibration ----------------------------------

def analyze_aris_hdf5_dataset(
    path: str | Path,
    *,
    display_db_span: float = 60.0,
    split: str = "x_test",
) -> dict:
    """Measure highlight-to-background, shadow depth, and yaw contrast on Marine Debris ARIS HDF5."""
    p = Path(path)
    y_key = "y_" + split.split("_")[-1]
    with h5py.File(str(p), "r") as f:
        cnames = [x.decode() if isinstance(x, bytes) else str(x) for x in f["class_names"][:]]
        x = np.asarray(f[split][:, :, :, 0], dtype=np.float32)
        y = np.asarray(f[y_key][:], dtype=np.int64)

    p99 = np.percentile(x, 99.0, axis=(1, 2))
    p50 = np.percentile(x, 50.0, axis=(1, 2))
    p05 = np.percentile(x, 5.0, axis=(1, 2))

    per_class = {}
    obj_hi_bg, obj_bg_sh, obj_hi_sh = [], [], []
    for cid, cname in enumerate(cnames):
        m = y == cid
        if not np.any(m):
            continue
        hi_bg = float(np.mean(p99[m] - p50[m]) * display_db_span)
        bg_sh = float(np.mean(p50[m] - p05[m]) * display_db_span)
        hi_sh = float(np.mean(p99[m] - p05[m]) * display_db_span)
        hi_sh_iqr = float(
            (np.percentile(p99[m] - p05[m], 75) - np.percentile(p99[m] - p05[m], 25)) * display_db_span
        )
        per_class[cname] = {
            "count": int(np.sum(m)),
            "highlight_above_bg_db": hi_bg,
            "shadow_below_bg_db": bg_sh,
            "highlight_to_shadow_db": hi_sh,
            "contrast_iqr_db": hi_sh_iqr,
        }
        if cname not in ("background", "platform"):
            obj_hi_bg.extend(((p99[m] - p50[m]) * display_db_span).tolist())
            obj_bg_sh.extend(((p50[m] - p05[m]) * display_db_span).tolist())
            obj_hi_sh.extend(((p99[m] - p05[m]) * display_db_span).tolist())

    del x, y
    gc.collect()

    return {
        "dataset": p.name,
        "split": split,
        "display_db_span": float(display_db_span),
        "n_frames": int(len(p99)),
        "mean_highlight_above_bg_db": float(np.mean(obj_hi_bg)),
        "mean_shadow_below_bg_db": float(np.mean(obj_bg_sh)),
        "mean_highlight_to_shadow_db": float(np.mean(obj_hi_sh)),
        "contrast_std_db": float(np.std(obj_hi_sh)),
        "per_class": per_class,
    }


def calibrate_aris_tank_scene(
    *,
    target_highlight_above_bg_db: float = 25.8,
    target_shadow_below_bg_db: float = 10.5,
    yaw_angles_deg: Sequence[float] = (0.0, 15.0, 30.0, 45.0, 60.0, 90.0),
    backend=core.Backend.Host,
) -> dict:
    """Calibrate a `3.0 MHz` ARIS `3x2x4 m` tank `MeshBVH` (`box`, `cast_shadow`, `sbr_bounces=2`) scene."""
    c_sos = 1482.3
    freq_hz = 3.0e6
    lam = c_sos / freq_hz
    bw_az_deg = 0.35
    L_arr = 0.886 * lam / np.radians(bw_az_deg)
    n_el = 64
    pitch = L_arr / (n_el - 1)

    def _eval_sim(yaw_deg: float, mu_db: float, noise_db: float) -> tuple[float, float, float]:
        cfg = {
            "name": "aris_3m_tank_cal",
            "sonar": "fls_750k",
            "fidelity": "free_field",
            "sonar_overrides": {
                "nominal_sound_speed": c_sos,
                "array": {
                    "layout": "uniform_line",
                    "count": n_el,
                    "pitch": float(pitch),
                    "axis": [0.0, 1.0, 0.0],
                    "boresight": [1.0, 0.0, 0.0],
                    "element_width": float(0.8 * min(pitch, 0.5 * lam)),
                    "element_height": 0.005,
                },
                "transmit": {
                    "kind": "point",
                    "lever_arm": [0.0, 0.0, 0.0],
                    "beamwidth_az": float(np.radians(28.0)),
                    "beamwidth_el": float(np.radians(14.0)),
                    "aperture_height": 0.005,
                    "waveform": {
                        "type": "lfm",
                        "f_start": float(freq_hz - 100.0e3),
                        "f_stop": float(freq_hz + 100.0e3),
                        "duration": 0.1e-3,
                        "window_alpha": 0.1,
                        "source_level_db_rms": 195.0,
                    },
                },
                "receive": {
                    "kind": "baseband",
                    "sample_rate": 250.0e3,
                    "adc_bits": 16,
                    "adc_full_scale": 1.0,
                    "sensitivity_db": -190.0,
                    "gain_db": 0.0,
                    "window": {"range": [0.8, 3.8]},
                    "tvg": None,
                },
            },
            "environment": {
                "base": "pool_20c_fresh",
                "water_depth_m": 2.0,
                "absorption": "francois_garrison",
            },
            "platform": {
                "position": [0.0, 0.0, 0.8],
                "rpy": [0.0, float(-np.radians(20.0)), 0.0],
                "velocity": [0.0, 0.0, 0.0],
            },
            "pings": {"count": 1, "interval": 0.1},
            "scene": [
                {
                    "type": "seafloor",
                    "label": "tank_floor",
                    "x_range": [1.0, 3.6],
                    "y_range": [-1.2, 1.2],
                    "density": 1500.0,
                    "lambert_mu_db": float(mu_db),
                },
                {
                    "type": "mesh",
                    "label": "debris_box",
                    "shape": "box",
                    "size": [0.22, 0.14, 0.25],
                    "origin": [2.2, 0.0, 1.875],
                    "heading_deg": float(yaw_deg),
                    "reflection": 0.90,
                    "max_edge_m": 0.03,
                    "sbr_bounces": 2,
                    "cast_shadow": True,
                    "resolved": True,
                },
            ],
            "reverberation": [],
            "receiver": {"adc": False, "ambient_noise": {"level_db": float(noise_db)}},
            "seed": 3000,
        }
        recs = run_scenario(cfg, backend=backend).records
        r_grid = np.linspace(1.2, 3.4, 96)
        b_grid = np.radians(np.linspace(-14.0, 14.0, 96))
        img = recon.fan_image(recs, r_grid, b_grid, interp="linear", window="hann", backend=backend)
        p_db = 10.0 * np.log10(np.maximum(np.abs(img.image) ** 2, 1.0e-30))
        rm = (r_grid >= 1.3) & (r_grid <= 1.85)
        tm = (r_grid >= 1.95) & (r_grid <= 2.35)
        sm = (r_grid >= 2.38) & (r_grid <= 3.10)
        bm = np.abs(np.degrees(b_grid)) <= 4.0
        bg_db = float(np.median(p_db[rm]))
        hi_db = float(np.percentile(p_db[np.ix_(tm, bm)], 98))
        sh_db = float(np.percentile(p_db[np.ix_(sm, bm)], 10))
        del recs, img, p_db
        gc.collect()
        return hi_db - bg_db, bg_db - sh_db, hi_db - sh_db

    # Small grid calibration over (tank lambert_mu_db, ambient_noise level_db) to match real tank contrast:
    uncal_hi_bg, uncal_bg_sh, uncal_hi_sh = _eval_sim(30.0, -24.0, 48.0)
    best = None
    for mu_db in (-34.0, -30.0, -27.0):
        for noise_db in (34.0, 38.0, 42.0):
            hi_bg, bg_sh, hi_sh = _eval_sim(30.0, mu_db, noise_db)
            err = (hi_bg - target_highlight_above_bg_db) ** 2 + 2.0 * (bg_sh - target_shadow_below_bg_db) ** 2
            if best is None or err < best[0]:
                best = (err, mu_db, noise_db, hi_bg, bg_sh, hi_sh)

    _, best_mu, best_noise, _, _, _ = best
    yaw_rows = []
    for y_deg in yaw_angles_deg:
        hi_bg, bg_sh, hi_sh = _eval_sim(float(y_deg), best_mu, best_noise)
        yaw_rows.append({
            "yaw_deg": float(y_deg),
            "highlight_above_bg_db": float(hi_bg),
            "shadow_below_bg_db": float(bg_sh),
            "highlight_to_shadow_db": float(hi_sh),
        })

    return {
        "calibrated_lambert_mu_db": float(best_mu),
        "calibrated_noise_level_db": float(best_noise),
        "uncalibrated_hi_to_shadow_db": float(uncal_hi_sh),
        "calibrated_mean_hi_above_bg_db": float(np.mean([r["highlight_above_bg_db"] for r in yaw_rows])),
        "calibrated_mean_shadow_below_bg_db": float(np.mean([r["shadow_below_bg_db"] for r in yaw_rows])),
        "calibrated_mean_hi_to_shadow_db": float(np.mean([r["highlight_to_shadow_db"] for r in yaw_rows])),
        "yaw_glint_span_db": float(
            max(r["highlight_to_shadow_db"] for r in yaw_rows)
            - min(r["highlight_to_shadow_db"] for r in yaw_rows)
        ),
        "yaw_sweep": yaw_rows,
    }
