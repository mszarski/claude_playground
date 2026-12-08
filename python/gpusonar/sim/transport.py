"""External tick bus for `realtime_host.RealtimeSimHost`: WGS-84 geodesy, transports, published payloads and the
sim-clock controls (RTSIM-4, sonar-eau0). Opt-in: nothing opens a socket unless a transport is built, and the UDP
transport binds only the address it is given (127.0.0.1 by default).

Geodesy (`GeoFrame`). The host simulates in a flat NED frame whose z is depth below the sea surface. Incoming ticks may
give (lat_deg, lon_deg, depth_m) instead; outgoing tracks carry both. Horizontal x (north), y (east) are the north and
east components of the WGS-84 local tangent plane at the frame origin of the point's position on the ellipsoid
(geodetic -> ECEF -> NED rotation: the standard WGS-84 formulas, a = 6378137 m, f = 1/298.257223563, as in
`environment_feeds.py`; via secondary, e.g. NIMA TR8350.2), and z is the depth itself, not the tangent-plane down
component: 25 km from the origin the sea surface lies about 49 m below the tangent plane (r^2 / 2R; ours), and an
acoustic simulator needs depth below the surface. The inverse is iterated to machine precision (ours). Velocities are
taken as NED at the point without rotating them by the meridian convergence (below 0.3 deg within 25 km at
latitudes under 60 deg; ours). `GeoFrame.needs_reanchor` and `GeoFrame.transform_from` give a new tangent frame and
map points into it; the host itself keeps one frame for a session (re-anchoring the LiveChain tracker state while
keeping track ids is not done: sonar-eau0 follow-up).

Transports (`TransportAdapter`): `poll()` returns decoded messages, `publish_report(payload)` sends one JSON event,
`publish_image(header, data)` one image frame, `publish_frame(bytes)` one GSFB block where the transport has a frame
destination. Built in, without dependencies: `QueueTransport` (in-process), `UdpJsonTransport` (one JSON object per
datagram; images as one length-prefixed binary datagram b"GSIF" + u32 header length + JSON header + payload, refused
when larger than a datagram), `StdioJsonTransport` (JSON lines on stdin/stdout, images inline as base64). `ZmqTransport`
uses `pyzmq` when it is installed (SUB for ticks, PUB for events) and refuses otherwise; it is not a dependency.

Messages in: a tick {"type": "tick", "sim_time_s", "ownship": STATE, "assets": {id: STATE}, "env_update": {...}}, with
STATE = {"ned": [x, y, z] | "lla": [lat_deg, lon_deg, depth_m], "rpy_deg" | "rpy_rad", "velocity_ned",
"rates_rad_s"}; or a command {"cmd": "reset" [, "seed"] | "trigger_ping" [, "waveform"] | "set_environment", ... |
"upsert_asset", "spec": {...} | "remove_asset", "asset_id" | "pause" | "resume" | "time_scale", "value" | "shutdown"}.

Events out: `gpusonar.sim_event.v1` {schema, event, sim_time_s, ping_sequence, t_tx, t_window_end, ownship_ned,
ownship_lla, detections, tracks (each with world_ned and world_lla), passive_bearings, timing_ms, assets} and
`gpusonar.image_frame.v1` {schema, mode, sim_time_s, grid_meta, dtype, shape, encoding} + the payload (`npz`).
"""

from __future__ import annotations

import base64
import io
import json
import math
import queue
import socket
import struct
import sys
import threading
import time
from abc import ABC, abstractmethod

import numpy as np

from ..environment_feeds import WGS84_A_M, WGS84_E2

SIM_EVENT_SCHEMA = "gpusonar.sim_event.v1"
IMAGE_FRAME_SCHEMA = "gpusonar.image_frame.v1"
TICK_SCHEMA = "gpusonar.sim_tick.v1"
IMAGE_MAGIC = b"GSIF"
MAX_DATAGRAM = 65507
REANCHOR_DISTANCE_M = 25.0e+3
COMMANDS = ("reset", "trigger_ping", "set_environment", "upsert_asset", "remove_asset", "pause", "resume", "time_scale",
            "shutdown")


# --- geodesy -----------------------------------------------------------------------------------------------------------

def geodetic_to_ecef(lat_deg, lon_deg, h_m):
    """WGS-84 geodetic (deg, deg, m above the ellipsoid) -> ECEF (m), vectorised."""
    lat, lon = np.radians(np.asarray(lat_deg, dtype=float)), np.radians(np.asarray(lon_deg, dtype=float))
    h = np.asarray(h_m, dtype=float)
    s, c = np.sin(lat), np.cos(lat)
    n = WGS84_A_M / np.sqrt(1.0 - WGS84_E2 * s * s)
    return np.stack([(n + h) * c * np.cos(lon), (n + h) * c * np.sin(lon), (n * (1.0 - WGS84_E2) + h) * s], axis=-1)


def ecef_to_geodetic(xyz):
    """ECEF (m) -> WGS-84 (lat_deg, lon_deg, h_m), iterated to convergence (vectorised)."""
    xyz = np.asarray(xyz, dtype=float)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - WGS84_E2))
    h = np.zeros_like(p)
    for _ in range(8):
        s = np.sin(lat)
        n = WGS84_A_M / np.sqrt(1.0 - WGS84_E2 * s * s)
        h = p / np.maximum(np.cos(lat), 1e-300) - n
        lat = np.arctan2(z, p * (1.0 - WGS84_E2 * n / (n + h)))
    return np.degrees(lat), np.degrees(lon), h


def _ecef_to_ned_matrix(lat_deg: float, lon_deg: float) -> np.ndarray:
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    sl, cl, so, co = math.sin(lat), math.cos(lat), math.sin(lon), math.cos(lon)
    return np.array([[-sl * co, -sl * so, cl],
                     [-so, co, 0.0],
                     [-cl * co, -cl * so, -sl]])


class GeoFrame:
    """The host's NED frame on the globe: origin (lat_deg, lon_deg, alt_m), x north, y east, z depth (docstring)."""

    def __init__(self, origin_lla):
        lat, lon, alt = (float(v) for v in (list(origin_lla) + [0.0])[:3])
        if not (-90.0 < lat < 90.0 and -180.0 <= lon <= 360.0 and math.isfinite(alt)):
            raise ValueError(f"GeoFrame: origin {origin_lla!r}: latitude in (-90, 90), longitude in [-180, 360]")
        self.origin_lla = (lat, lon, alt)
        self._r = _ecef_to_ned_matrix(lat, lon)
        self._o = geodetic_to_ecef(lat, lon, alt)

    def _horizontal(self, lat, lon):
        d = geodetic_to_ecef(lat, lon, np.full(np.shape(lat), self.origin_lla[2])) - self._o
        ned = d @ self._r.T
        return ned[..., 0], ned[..., 1]

    def lla_to_ned(self, lat_deg, lon_deg, depth_m):
        """(lat, lon, depth below the surface) -> (x north, y east, z depth) in this frame; arrays or scalars."""
        lat, lon = np.asarray(lat_deg, dtype=float), np.asarray(lon_deg, dtype=float)
        x, y = self._horizontal(lat, lon)
        z = np.asarray(depth_m, dtype=float) + self.origin_lla[2]
        return np.stack(np.broadcast_arrays(x, y, z), axis=-1)

    def ned_to_lla(self, x, y, z):
        """Inverse of `lla_to_ned` (iterated)."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        tx, ty = np.broadcast_arrays(x, y)
        guess = self._o + np.stack([tx, ty, np.zeros_like(tx)], axis=-1) @ self._r
        lat, lon, _ = ecef_to_geodetic(guess)
        for _ in range(6):
            fx, fy = self._horizontal(lat, lon)
            ex, ey = tx - fx, ty - fy
            if np.all(np.abs(ex) < 1e-9) and np.all(np.abs(ey) < 1e-9):
                break
            m_rad = WGS84_A_M * (1.0 - WGS84_E2) / (1.0 - WGS84_E2 * np.sin(np.radians(lat)) ** 2) ** 1.5
            n_rad = WGS84_A_M / np.sqrt(1.0 - WGS84_E2 * np.sin(np.radians(lat)) ** 2)
            lat = lat + np.degrees(ex / m_rad)
            lon = lon + np.degrees(ey / (n_rad * np.cos(np.radians(lat))))
        depth = np.asarray(z, dtype=float) - self.origin_lla[2]
        return np.stack(np.broadcast_arrays(lat, lon, depth), axis=-1)

    def needs_reanchor(self, position_ned, threshold_m: float = REANCHOR_DISTANCE_M) -> bool:
        """True when a position is farther than `threshold_m` horizontally from the origin."""
        p = np.asarray(position_ned, dtype=float)
        return bool(np.hypot(p[0], p[1]) > float(threshold_m))

    def reanchored(self, position_ned) -> "GeoFrame":
        """A new frame with its origin under `position_ned` (same altitude)."""
        lla = self.ned_to_lla(*np.asarray(position_ned, dtype=float)[:3])
        return GeoFrame((float(lla[0]), float(lla[1]), self.origin_lla[2]))

    def transform_from(self, other: "GeoFrame", points_ned) -> np.ndarray:
        """Points given in `other`'s frame, in this frame (through latitude and longitude; depth kept)."""
        p = np.atleast_2d(np.asarray(points_ned, dtype=float))
        lla = other.ned_to_lla(p[:, 0], p[:, 1], p[:, 2])
        return self.lla_to_ned(lla[:, 0], lla[:, 1], lla[:, 2])


# --- messages ----------------------------------------------------------------------------------------------------------

def state_from_message(msg: dict, t_s: float, frame: GeoFrame | None):
    """A tick STATE mapping (module docstring) -> realtime_host.TickState."""
    from .realtime_host import TickState
    if not isinstance(msg, dict):
        raise ValueError("a tick state is a mapping")
    known = {"ned", "lla", "rpy_deg", "rpy_rad", "velocity_ned", "rates_rad_s"}
    unknown = set(msg) - known
    if unknown:
        raise ValueError(f"tick state: unknown keys {sorted(unknown)} (known: {sorted(known)})")
    if ("ned" in msg) == ("lla" in msg):
        raise ValueError("tick state: give exactly one of ned or lla")
    if "lla" in msg:
        if frame is None:
            raise ValueError("tick state in lla needs a frame origin (GeoFrame / --origin-lla)")
        pos = frame.lla_to_ned(*[float(v) for v in msg["lla"]])
    else:
        pos = msg["ned"]
    out = {"position_ned": pos, "velocity_ned": msg.get("velocity_ned", (0.0, 0.0, 0.0)),
           "rates_rad_s": msg.get("rates_rad_s", (0.0, 0.0, 0.0))}
    if "rpy_deg" in msg and "rpy_rad" in msg:
        raise ValueError("tick state: give rpy_rad or rpy_deg, not both")
    if "rpy_deg" in msg:
        out["rpy_deg"] = msg["rpy_deg"]
    elif "rpy_rad" in msg:
        out["rpy_rad"] = msg["rpy_rad"]
    return TickState.from_any(out, t_s)


def tick_message(sim_time_s: float, ownship: dict, assets: dict | None = None, env_update: dict | None = None) -> dict:
    """Build a tick message (what an external engine sends)."""
    msg = {"type": "tick", "schema": TICK_SCHEMA, "sim_time_s": float(sim_time_s), "ownship": ownship,
           "assets": assets or {}}
    if env_update:
        msg["env_update"] = env_update
    return msg


def _finite(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    if isinstance(obj, np.generic):
        return _finite(obj.item())
    if isinstance(obj, np.ndarray):
        return _finite(obj.tolist())
    return obj


def sim_event_payload(event, frame: GeoFrame | None = None) -> dict:
    """A realtime_host.PublishedEvent (ping or passive_chunk) -> the `gpusonar.sim_event.v1` mapping."""
    rep = event.report or {}
    own = list(event.ownship_ned) if event.ownship_ned is not None else None
    tracks = []
    for tr in rep.get("tracks", []) or []:
        t = dict(tr)
        z = t.get("z", own[2] if own is not None else 0.0)
        world = [float(t.get("x", float("nan"))), float(t.get("y", float("nan"))), float(z if z is not None else 0.0)]
        t["world_ned"] = world
        if frame is not None and all(math.isfinite(v) for v in world):
            t["world_lla"] = [float(v) for v in frame.ned_to_lla(*world)]
        tracks.append(t)
    out = {
        "schema": SIM_EVENT_SCHEMA,
        "event": event.kind,
        "sim_time_s": float(event.sim_time_s),
        "ping_sequence": int(event.sequence),
        "t_tx": event.t_tx,
        "t_window_end": event.t_window_end,
        "ownship_ned": own,
        "ownship_lla": (None if frame is None or own is None else [float(v) for v in frame.ned_to_lla(*own)]),
        "detections": rep.get("detections", []),
        "tracks": tracks,
        "passive_bearings": rep.get("passive_bearings", []),
        "timing_ms": dict(event.timing_ms),
        "assets": list(event.assets),
    }
    if event.kind == "passive_chunk" and event.record is not None:
        arr = np.asarray(event.record.samples.array)
        out["chunk"] = {"n_channels": int(arr.shape[0]), "n_samples": int(arr.shape[1]),
                        "sample_rate": float(event.record.samples.sample_rate),
                        "rms": [float(v) for v in np.sqrt(np.mean(np.abs(arr) ** 2, axis=1))]}
    return _finite(out)


def image_frame(mode: str, sim_time_s: float, grid_meta: dict, power) -> tuple[dict, bytes]:
    """(header, payload) of a `gpusonar.image_frame.v1` frame: `power` (float32) as an uncompressed .npz."""
    if mode not in ("fls", "sas"):
        raise ValueError("image frame mode: fls or sas")
    arr = np.asarray(power, dtype=np.float32)
    buf = io.BytesIO()
    np.savez(buf, power=arr)
    header = {"schema": IMAGE_FRAME_SCHEMA, "mode": mode, "sim_time_s": float(sim_time_s),
              "grid_meta": _finite(dict(grid_meta)), "dtype": "float32", "shape": list(arr.shape), "encoding": "npz"}
    return header, buf.getvalue()


def decode_image_frame(header: dict, payload: bytes) -> np.ndarray:
    if header.get("schema") != IMAGE_FRAME_SCHEMA or header.get("encoding") != "npz":
        raise ValueError("not a gpusonar.image_frame.v1 npz frame")
    with np.load(io.BytesIO(payload)) as z:
        return z["power"]


def pack_image_datagram(header: dict, payload: bytes) -> bytes:
    h = json.dumps(header).encode()
    return IMAGE_MAGIC + struct.pack(">I", len(h)) + h + payload


def unpack_image_datagram(data: bytes) -> tuple[dict, bytes]:
    if data[:4] != IMAGE_MAGIC:
        raise ValueError("not an image datagram")
    (n,) = struct.unpack(">I", data[4:8])
    return json.loads(data[8:8 + n].decode()), data[8 + n:]


# --- transports --------------------------------------------------------------------------------------------------------

class TransportAdapter(ABC):
    """Plug-in point for a tick bus (gRPC, DDS, ROS 2, HLA/DIS adapters implement these few methods)."""

    @abstractmethod
    def poll(self, timeout_s: float = 0.0) -> list:
        """Decoded incoming messages (ticks and commands), waiting at most `timeout_s` for the first."""

    def poll_ticks(self, timeout_s: float = 0.0) -> list:
        return self.poll(timeout_s)

    @abstractmethod
    def publish_report(self, payload: dict) -> None:
        """Send one event mapping."""

    def publish_image(self, header: dict, payload: bytes) -> None:
        self.publish_report(dict(header, data_b64=base64.b64encode(payload).decode()))

    def publish_frame(self, block: bytes) -> None:
        """Send one GSFB block (transports without a frame destination drop it)."""

    def close(self) -> None:
        pass


class QueueTransport(TransportAdapter):
    """In-process transport: `inbox` (queue.Queue of mappings) in, `published` / `images` / `frames` lists out."""

    def __init__(self):
        self.inbox: queue.Queue = queue.Queue()
        self.published: list = []
        self.images: list = []
        self.frames: list = []

    def send(self, msg: dict) -> None:
        self.inbox.put(msg)

    def poll(self, timeout_s: float = 0.0) -> list:
        out = []
        try:
            out.append(self.inbox.get(timeout=timeout_s) if timeout_s > 0 else self.inbox.get_nowait())
        except queue.Empty:
            return out
        while True:
            try:
                out.append(self.inbox.get_nowait())
            except queue.Empty:
                return out

    def publish_report(self, payload: dict) -> None:
        self.published.append(payload)

    def publish_image(self, header: dict, payload: bytes) -> None:
        self.images.append((header, payload))

    def publish_frame(self, block: bytes) -> None:
        self.frames.append(block)


def _addr(value, default_host: str = "127.0.0.1"):
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        return str(value[0]), int(value[1])
    s = str(value)
    if ":" in s:
        h, p = s.rsplit(":", 1)
        return (h or default_host), int(p)
    return default_host, int(s)


class UdpJsonTransport(TransportAdapter):
    """Ticks and commands as JSON datagrams on `listen` (default 127.0.0.1, port 0: any free port, see `.address`);
    events as JSON datagrams to `publish_to`, GSFB blocks to `frames_to` (both optional)."""

    def __init__(self, listen=("127.0.0.1", 0), publish_to=None, frames_to=None):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:                                   # ask for room for a burst of ticks while a ping is synthesised
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        except OSError:
            pass
        self.sock.bind(_addr(listen))
        self.address = self.sock.getsockname()
        self.publish_to = _addr(publish_to)
        self.frames_to = _addr(frames_to)
        self._out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.bad_datagrams = 0

    def poll(self, timeout_s: float = 0.0) -> list:
        out = []
        self.sock.settimeout(timeout_s if timeout_s > 0 else 0.0)
        while True:
            try:
                data, _ = self.sock.recvfrom(MAX_DATAGRAM)
            except (BlockingIOError, socket.timeout):
                return out
            try:
                for line in data.decode().splitlines():
                    if line.strip():
                        out.append(json.loads(line))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self.bad_datagrams += 1
            self.sock.settimeout(0.0)

    def publish_report(self, payload: dict) -> None:
        if self.publish_to is None:
            return
        data = json.dumps(payload).encode()
        if len(data) > MAX_DATAGRAM:
            raise ValueError(f"event of {len(data)} bytes does not fit a UDP datagram")
        self._out.sendto(data, self.publish_to)

    def publish_image(self, header: dict, payload: bytes) -> None:
        if self.publish_to is None:
            return
        data = pack_image_datagram(header, payload)
        if len(data) > MAX_DATAGRAM:
            raise ValueError(f"image frame of {len(data)} bytes does not fit a UDP datagram; use the stdio or ZeroMQ "
                             "transport for large frames")
        self._out.sendto(data, self.publish_to)

    def publish_frame(self, block: bytes) -> None:
        if self.frames_to is not None:
            self._out.sendto(block, self.frames_to)

    def close(self) -> None:
        self.sock.close()
        self._out.close()


class StdioJsonTransport(TransportAdapter):
    """JSON lines in from `infile` (a reader thread), JSON lines out to `outfile` (images inline as base64)."""

    def __init__(self, infile=None, outfile=None):
        self.infile = infile if infile is not None else sys.stdin
        self.outfile = outfile if outfile is not None else sys.stdout
        self._q: queue.Queue = queue.Queue()
        self.eof = False
        self.bad_lines = 0
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        for line in self.infile:
            line = line.strip()
            if not line:
                continue
            try:
                self._q.put(json.loads(line))
            except json.JSONDecodeError:
                self.bad_lines += 1
        self.eof = True
        self._q.put(None)

    def poll(self, timeout_s: float = 0.0) -> list:
        out = []
        try:
            first = self._q.get(timeout=timeout_s) if timeout_s > 0 else self._q.get_nowait()
        except queue.Empty:
            return out
        items = [first]
        while True:
            try:
                items.append(self._q.get_nowait())
            except queue.Empty:
                break
        for m in items:
            if m is None:
                out.append({"cmd": "shutdown", "reason": "eof"})
            else:
                out.append(m)
        return out

    def publish_report(self, payload: dict) -> None:
        self.outfile.write(json.dumps(payload) + "\n")
        self.outfile.flush()


class ZmqTransport(TransportAdapter):
    """ZeroMQ SUB (ticks, commands) / PUB (events) when `pyzmq` is installed; refused otherwise (not a dependency)."""

    def __init__(self, sub_endpoint: str, pub_endpoint: str):
        try:
            import zmq
        except ImportError as e:
            raise RuntimeError("ZmqTransport needs pyzmq, which is not installed (it is optional; use the udp or "
                               "stdio transport)") from e
        self._zmq = zmq
        self.ctx = zmq.Context.instance()
        self.sub = self.ctx.socket(zmq.SUB)
        self.sub.connect(sub_endpoint)
        self.sub.setsockopt(zmq.SUBSCRIBE, b"")
        self.pub = self.ctx.socket(zmq.PUB)
        self.pub.bind(pub_endpoint)

    def poll(self, timeout_s: float = 0.0) -> list:
        out = []
        if self.sub.poll(int(timeout_s * 1e3)):
            while True:
                try:
                    out.append(json.loads(self.sub.recv(self._zmq.NOBLOCK).decode()))
                except self._zmq.Again:
                    break
        return out

    def publish_report(self, payload: dict) -> None:
        self.pub.send(json.dumps(payload).encode())

    def publish_image(self, header: dict, payload: bytes) -> None:
        self.pub.send_multipart([json.dumps(header).encode(), payload])

    def close(self) -> None:
        self.sub.close()
        self.pub.close()


# --- the sim clock and the serving loop ---------------------------------------------------------------------------------

class SimClock:
    """Sim-clock controls. `paused`: ticks are dropped (not applied) until `resume`. `time_scale`: sim seconds per
    wall second for a self-paced sender (`pace`); an externally ticked host follows the ticks' own times."""

    def __init__(self, time_scale: float = 1.0):
        self.set_time_scale(time_scale)
        self.paused = False
        self.dropped_ticks = 0
        self._wall0 = None
        self._sim0 = None

    def set_time_scale(self, value: float) -> None:
        v = float(value)
        if not (v > 0.0 and math.isfinite(v)):
            raise ValueError("time_scale must be finite and > 0")
        self.time_scale = v
        self._wall0 = None

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False
        self._wall0 = None

    def reset(self) -> None:
        self.paused = False
        self.dropped_ticks = 0
        self._wall0 = None

    def pace(self, sim_time_s: float) -> float:
        """Sleep until wall time catches up with `sim_time_s` at `time_scale`; returns the seconds slept."""
        now = time.monotonic()
        if self._wall0 is None:
            self._wall0, self._sim0 = now, float(sim_time_s)
            return 0.0
        due = self._wall0 + (float(sim_time_s) - self._sim0) / self.time_scale
        wait = due - now
        if wait > 0:
            time.sleep(wait)
            return wait
        return 0.0


def publish_events(transport: TransportAdapter, events, frame: GeoFrame | None = None, imager=None) -> int:
    """Hand a tick's events to the transport; `imager(event) -> (mode, grid_meta, power)` or None adds image frames."""
    n = 0
    for ev in events:
        if ev.kind == "gsfb_frames":
            for block in ev.frames:
                transport.publish_frame(block)
            continue
        payload = sim_event_payload(ev, frame)
        payload["t_publish_s"] = float(ev.sim_time_s)
        transport.publish_report(payload)
        n += 1
        if imager is not None and ev.kind == "ping":
            got = imager(ev)
            if got is not None:
                mode, meta, power = got
                header, data = image_frame(mode, ev.sim_time_s, meta, power)
                transport.publish_image(header, data)
    return n


def serve(host, transport: TransportAdapter, *, frame: GeoFrame | None = None, clock: SimClock | None = None,
          idle_timeout_s: float | None = None, max_ticks: int | None = None, poll_s: float = 0.05,
          imager=None, on_event=None) -> dict:
    """Run `host` from `transport` until a `shutdown` command, `max_ticks` applied ticks, or `idle_timeout_s` without a
    message. Returns counters."""
    clock = clock or SimClock()
    stats = {"ticks": 0, "commands": 0, "published": 0, "errors": 0, "reason": None}
    idle_since = time.monotonic()
    while True:
        msgs = transport.poll(poll_s)
        if not msgs:
            if idle_timeout_s is not None and time.monotonic() - idle_since > idle_timeout_s:
                stats["reason"] = "idle"
                return stats
            continue
        idle_since = time.monotonic()
        for m in msgs:
            if not isinstance(m, dict):
                stats["errors"] += 1
                continue
            if "cmd" in m:
                stats["commands"] += 1
                cmd = m["cmd"]
                if cmd not in COMMANDS:
                    stats["errors"] += 1
                    transport.publish_report({"schema": SIM_EVENT_SCHEMA, "event": "error",
                                              "message": f"unknown command {cmd!r} (one of {list(COMMANDS)})"})
                    continue
                if cmd == "shutdown":
                    stats["reason"] = "shutdown"
                    return stats
                try:
                    if cmd == "reset":
                        host.reset(m.get("seed"))
                        clock.reset()
                    elif cmd == "trigger_ping":
                        host.trigger_ping(m.get("waveform"))
                    elif cmd == "set_environment":
                        host.set_environment(**{k: v for k, v in m.items() if k != "cmd"})
                    elif cmd == "upsert_asset":
                        host.upsert_asset(m["spec"])
                    elif cmd == "remove_asset":
                        host.remove_asset(m["asset_id"])
                    elif cmd == "pause":
                        clock.pause()
                    elif cmd == "resume":
                        clock.resume()
                    elif cmd == "time_scale":
                        clock.set_time_scale(m["value"])
                except (KeyError, TypeError, ValueError) as e:       # reported, the loop goes on
                    stats["errors"] += 1
                    transport.publish_report({"schema": SIM_EVENT_SCHEMA, "event": "error", "message": f"{cmd}: {e}"})
                continue
            if m.get("type", "tick") != "tick":
                stats["errors"] += 1
                continue
            if clock.paused:
                clock.dropped_ticks += 1
                continue
            try:
                t = float(m["sim_time_s"])
                own = state_from_message(m["ownship"], t, frame)
                assets = {k: state_from_message(v, t, frame) for k, v in (m.get("assets") or {}).items()}
                events = host.on_tick(t, own, assets, env_update=m.get("env_update"))
            except (KeyError, TypeError, ValueError) as e:        # a malformed tick is reported, never applied
                stats["errors"] += 1
                transport.publish_report({"schema": SIM_EVENT_SCHEMA, "event": "error", "message": f"tick: {e}"})
                continue
            stats["ticks"] += 1
            stats["published"] += publish_events(transport, events, frame, imager)
            if on_event is not None:
                for ev in events:
                    on_event(ev)
            if max_ticks is not None and stats["ticks"] >= max_ticks:
                stats["reason"] = "max_ticks"
                return stats
