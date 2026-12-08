"""Real-time tick-driven simulation host: a mutable world fed by an external engine's ticks (RTSIM-2 and the scheduling
and streaming half of RTSIM-3; sonar-eau0). Opt-in: nothing else in the suite builds one, and every record it makes is
`simulator.simulate_ping`'s with the RTSIM-1 (D-377) pose buffers, so no shipped scene or result moves.

An external world, digital twin or wargame pushes the ownship and its assets on a 10-100 Hz tick
(`on_tick(sim_time_s, ownship, assets)`); the host keeps one C^1 Hermite `core.PoseRingBuffer` per moving thing
(D-377), transmits on a schedule or on request, and synthesises each ping only once the sim clock has passed the end
of its receive window, so a ping is never published before every echo in it could physically have arrived
(t_publish >= t_tx + T_window). The ping is `simulate_ping(..., ownship_pose_buffer=, target_pose_buffers=,
exact_ray_doppler=)`: every asset is taken at its retarded hit time and the ownship's sub-ping trajectory is in the
record's `navigation.ins` (D-377). The completed record then goes through `LiveChain.process` when a chain is given.

What it holds, and what it never rebuilds per tick:

- The static world (`static_scene`: seafloor, walls, fixed targets) and the propagation provider are built once by the
  caller and only read here; a ping forks the static scene's lists and appends the dynamic scatterers to the copy.
- Assets (`AssetSpec`, `upsert_asset` / `remove_asset` at any tick): `point` (one scatterer of the given target
  strength), `highlights` (rigid body-frame highlight offsets, each with its own pose buffer: position
  p + R(rpy) r_b and velocity v + R (omega_b x r_b), omega_b taken as the Euler rates, a small-angle approximation;
  ours), and `passive_source` (a radiator of `sim/sources.py` signals, e.g. `ship_signature`, whose random DEMON and
  machinery phases are drawn once at upsert so its lines run on phase-continuously across pings and chunks). Shapes,
  spheres, cylinders and meshes are refused (not carried by the tick host yet).
- Rolling ship-wake ribbons (`wake_config` on an asset; opt-in): while the asset is a surface ship (z < 10 m,
  horizontal speed > 1 m/s; the task's rule), its stern position is appended every `ribbon_spacing_s`; segments older
  than `duration_s` are pruned. Each segment carries its own deterministic scatterers (seeded by the segment's index,
  so a segment's speckle is the same from ping to ping) placed with `wakes.ShipWake`'s plume law at the segment's
  age: width W(tau), depth scale H(tau), void fraction U0 exp(-tau/tau_e) exp(-2 y^2/W^2) exp(-z/H) and the
  volumetric s_v per unit void fraction of `wakes.py` (Hall 1989; Trevorrow et al. 1994; Medwin and Clay 1998: via
  secondary, as in that module). Importance sampling as `ShipWake.scatterers_at` (ours): the expected sum of the
  scatterers' intensities is the volume integral of s_v over the ribbon. The wake curtain loss
  (`wakes.apply_wake_curtain`) is not applied to ribbons.

Stream modes (`stream_mode`):

- `ping_complete` (default): one `PublishedEvent(kind="ping")` per completed ping, carrying the record and the
  chain's report.
- `gsfb_frames`: the same pings, and the continuous 24-bit capture stream cut into GSFB blocks
  (`sources.flank_stream.CausalStreamFramer`) as the sim clock advances, never into a window not yet synthesised:
  what `sonar_live --udp` or Holoscan's `UdpSourceOp` take from a capture board. Needs a real passband sonar.
- `passive_chunks`: no transmissions; every `chunk_duration_s` (0.5 s) a listening record of exactly that length,
  back to back on one sample clock, is synthesised from the passive sources and published as
  `PublishedEvent(kind="passive_chunk")`. Tonal and machinery lines and the DEMON envelope are functions of absolute
  sim time (sim/sources.py), so adjacent chunks join with continuous phase. The broadband cavitation noise and the
  receiver noise are drawn afresh per synthesis: each chunk is synthesised `chunk_overlap_s` (0.05 s) longer and the
  next chunk's head is crossfaded with that tail (raised-cosine weights summing to one; ours), so the joins carry no
  step (without it the off-line band power of the stream rose by 4e+5 in the test) at the price of one overlap of
  latency and a noise-variance dip to half at each join's midpoint; it is not one continuous noise realisation.

Determinism: every random draw comes from `np.random.default_rng([seed, stream, index])`, so a run is reproducible
from its seed and the tick sequence, whatever the wall-clock timing.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .. import _gpusonar as core
from ..sonar import SonarModel, window_end_s
from . import simulator
from .scene import Scene

ASSET_KINDS = ("point", "highlights", "passive_source")
REFUSED_KINDS = ("sphere", "cylinder", "mesh")
STREAM_MODES = ("ping_complete", "gsfb_frames", "passive_chunks")
WAKE_KEYS = ("beam_m", "draft_m", "duration_s", "decay_time_s", "spreading_time_s", "void_fraction_0",
             "scatterers_per_segment", "ribbon_spacing_s", "surface_z", "stern_offset_m", "seed")
DEPLOY_KEYS = ("chain", "ping_interval_s", "stream_mode", "chunk_duration_s", "chunk_overlap_s", "noise_rms", "adc",
               "exact_ray_doppler", "ins_rate", "passive_in_pings")
SURFACE_SHIP_MAX_Z_M = 10.0          # the task's rule for a wake-making surface ship (ours, docs/tasks/REALTIME_...)
SURFACE_SHIP_MIN_SPEED_M_S = 1.0
# Random streams (np.random.default_rng([seed, STREAM, index])).
_RNG_PING, _RNG_CHUNK, _RNG_SOURCE, _RNG_WAKE = 1, 2, 3, 4


def _vec3(v, name: str) -> tuple[float, float, float]:
    a = np.asarray(v, dtype=float).reshape(-1)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{name}: three finite numbers, got {v!r}")
    return float(a[0]), float(a[1]), float(a[2])


@dataclass
class TickState:
    """One timestamped state of the ownship or an asset in the host's NED frame (z down, m; angles rad)."""
    t_s: float
    position_ned: tuple
    rpy_rad: tuple = (0.0, 0.0, 0.0)
    velocity_ned: tuple = (0.0, 0.0, 0.0)
    rates_rad_s: tuple = (0.0, 0.0, 0.0)

    def __post_init__(self):
        self.t_s = float(self.t_s)
        if not math.isfinite(self.t_s):
            raise ValueError("TickState.t_s must be finite")
        self.position_ned = _vec3(self.position_ned, "position_ned")
        self.rpy_rad = _vec3(self.rpy_rad, "rpy_rad")
        self.velocity_ned = _vec3(self.velocity_ned, "velocity_ned")
        self.rates_rad_s = _vec3(self.rates_rad_s, "rates_rad_s")

    @classmethod
    def from_any(cls, value, t_s: float | None = None) -> "TickState":
        """A TickState, or a mapping {position_ned, rpy_rad | rpy_deg, velocity_ned, rates_rad_s[, t_s]}."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise ValueError(f"a tick state is a mapping, got {type(value).__name__}")
        known = {"t_s", "position_ned", "rpy_rad", "rpy_deg", "velocity_ned", "rates_rad_s"}
        unknown = set(value) - known
        if unknown:
            raise ValueError(f"tick state: unknown keys {sorted(unknown)} (known: {sorted(known)})")
        if "rpy_rad" in value and "rpy_deg" in value:
            raise ValueError("tick state: give rpy_rad or rpy_deg, not both")
        rpy = value.get("rpy_rad", (0.0, 0.0, 0.0))
        if "rpy_deg" in value:
            rpy = tuple(math.radians(float(a)) for a in value["rpy_deg"])
        t = value.get("t_s", t_s)
        if t is None:
            raise ValueError("tick state: no time (t_s)")
        if "position_ned" not in value:
            raise ValueError("tick state: no position_ned")
        return cls(t, value["position_ned"], rpy, value.get("velocity_ned", (0.0, 0.0, 0.0)),
                   value.get("rates_rad_s", (0.0, 0.0, 0.0)))


@dataclass
class AssetSpec:
    """What an asset is. `kind`: point | highlights | passive_source (sphere, cylinder and mesh are refused).

    point: `target_strength_db` (dB re 1 m^2), required.
    highlights: `shape_config = {"offsets_m": [[x, y, z], ...] body frame, "target_strength_db": scalar or one per
    offset}`.
    passive_source: `radiated_noise` = one `sim/sources.py` signal mapping or a list of them (e.g.
    {"type": "ship_signature", ...}); with `target_strength_db` it also echoes as a point.
    `wake_config`: opt-in rolling wake ribbon (keys in WAKE_KEYS). `cast_shadow`: refused when true (not carried).
    """
    asset_id: str
    kind: str = "point"
    target_strength_db: float | None = None
    shape_config: dict | None = None
    radiated_noise: object = None
    cast_shadow: bool = False
    wake_config: dict | None = None

    def __post_init__(self):
        self.asset_id = str(self.asset_id)
        if not self.asset_id:
            raise ValueError("AssetSpec: asset_id must be a non-empty string")
        kind = str(self.kind).lower()
        if kind in REFUSED_KINDS:
            raise ValueError(f"AssetSpec {self.asset_id!r}: kind {kind!r} is not carried by the tick host yet "
                             f"(one of {ASSET_KINDS}; sonar-eau0)")
        if kind not in ASSET_KINDS:
            raise ValueError(f"AssetSpec {self.asset_id!r}: kind {kind!r}: one of {ASSET_KINDS}")
        self.kind = kind
        if self.cast_shadow:
            raise ValueError(f"AssetSpec {self.asset_id!r}: cast_shadow is not carried for moving assets (scene "
                             "occluders are for targets that do not move)")
        if kind == "point" and self.target_strength_db is None:
            raise ValueError(f"AssetSpec {self.asset_id!r}: a point needs target_strength_db")
        if kind == "highlights":
            cfg = self.shape_config or {}
            offs = np.asarray(cfg.get("offsets_m", []), dtype=float)
            if offs.ndim != 2 or offs.shape[1] != 3 or len(offs) == 0:
                raise ValueError(f"AssetSpec {self.asset_id!r}: highlights need shape_config.offsets_m [[x, y, z], ...]")
            ts = cfg.get("target_strength_db", self.target_strength_db)
            if ts is None:
                raise ValueError(f"AssetSpec {self.asset_id!r}: highlights need a target_strength_db")
            ts_arr = np.broadcast_to(np.asarray(ts, dtype=float), (len(offs),))
            if not np.all(np.isfinite(ts_arr)):
                raise ValueError(f"AssetSpec {self.asset_id!r}: target_strength_db must be finite")
        if kind == "passive_source" and not self.radiated_noise:
            raise ValueError(f"AssetSpec {self.asset_id!r}: a passive_source needs radiated_noise (a source signal)")
        if self.wake_config is not None:
            if not isinstance(self.wake_config, dict):
                raise ValueError(f"AssetSpec {self.asset_id!r}: wake_config must be a mapping")
            unknown = set(self.wake_config) - set(WAKE_KEYS)
            if unknown:
                raise ValueError(f"AssetSpec {self.asset_id!r}: wake_config: unknown keys {sorted(unknown)} "
                                 f"(known: {list(WAKE_KEYS)})")

    @classmethod
    def from_any(cls, value) -> "AssetSpec":
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise ValueError("an asset spec is a mapping")
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(value) - known
        if unknown:
            raise ValueError(f"asset spec: unknown keys {sorted(unknown)} (known: {sorted(known)})")
        return cls(**value)


@dataclass
class PublishedEvent:
    """What the host hands its publisher. kind: ping | passive_chunk | gsfb_frames.
    `sim_time_s` is the sim time at which it was published (the tick that completed it)."""
    kind: str
    sim_time_s: float
    sequence: int = 0
    t_tx: float | None = None
    t_window_end: float | None = None
    record: object = None
    report: dict | None = None
    frames: list = field(default_factory=list)
    ownship_ned: tuple | None = None
    timing_ms: dict = field(default_factory=dict)
    assets: list = field(default_factory=list)


class WakeRibbon:
    """A rolling aerated wake behind a manoeuvring surface ship (module docstring; opt-in through wake_config)."""

    def __init__(self, cfg: dict | None, seed: int):
        cfg = dict(cfg or {})
        self.beam_m = float(cfg.get("beam_m", 8.0))
        self.draft_m = float(cfg.get("draft_m", 3.5))
        self.duration_s = float(cfg.get("duration_s", 180.0))
        self.decay_time_s = float(cfg.get("decay_time_s", 75.0))
        self.spreading_time_s = cfg.get("spreading_time_s")
        self.void_fraction_0 = float(cfg.get("void_fraction_0", 1.0e-5))
        self.per_segment = int(cfg.get("scatterers_per_segment", 24))
        self.spacing_s = float(cfg.get("ribbon_spacing_s", 1.0))
        self.surface_z = float(cfg.get("surface_z", 0.0))
        self.stern_offset_m = float(cfg.get("stern_offset_m", 0.0))
        self.seed = int(cfg.get("seed", seed))
        if not (self.beam_m > 0 and self.draft_m > 0 and self.duration_s > 0 and self.decay_time_s > 0
                and self.spacing_s > 0 and self.per_segment >= 1 and self.void_fraction_0 >= 0):
            raise ValueError("wake_config: beam_m, draft_m, duration_s, decay_time_s, ribbon_spacing_s must be > 0, "
                             "scatterers_per_segment >= 1, void_fraction_0 >= 0")
        self.samples: list = []           # (t, x, y, speed, global index)
        self._next_index = 0

    def append(self, t: float, position, velocity) -> bool:
        """Add the ship's stern position at time t when it is a surface ship under way; prune old samples."""
        p = np.asarray(position, dtype=float)
        v = np.asarray(velocity, dtype=float)
        speed = float(np.hypot(v[0], v[1]))
        added = False
        if p[2] < SURFACE_SHIP_MAX_Z_M and speed > SURFACE_SHIP_MIN_SPEED_M_S:
            if not self.samples or t - self.samples[-1][0] >= self.spacing_s - 1e-9:
                ahead = v[:2] / speed
                xy = p[:2] - self.stern_offset_m * ahead
                self.samples.append((float(t), float(xy[0]), float(xy[1]), speed, self._next_index))
                self._next_index += 1
                added = True
        self.prune(t)
        return added

    def prune(self, t: float) -> None:
        while len(self.samples) >= 2 and t - self.samples[1][0] > self.duration_s:
            self.samples.pop(0)

    def _width(self, tau, speed):
        ts = float(self.spreading_time_s) if self.spreading_time_s is not None else max(self.beam_m / max(speed, 1e-6), 1.0)
        return 1.5 * self.beam_m * np.power(1.0 + np.maximum(tau, 0.0) / ts, 0.28)

    def _depth_scale(self, tau):
        return 2.0 * self.draft_m * np.exp(-np.maximum(tau, 0.0) / (3.0 * self.decay_time_s))

    def scatterers_at(self, t: float, frequency_hz: float, sound_speed: float, speckle: bool = True):
        """(positions [N, 3], amplitudes [N]) of every segment's scatterers at sim time t (zero velocity). With
        `speckle=False` the amplitudes are the real RMS values (the expected intensities' square roots)."""
        from scipy.special import erf, erfinv

        from .wakes import _unit_void_depth_tables
        if len(self.samples) < 2:
            return np.zeros((0, 3)), np.zeros(0, dtype=complex)
        m = self.per_segment
        y_mass = float(erf(3.0 / np.sqrt(2.0)))
        z_mass = float(1.0 - np.exp(-6.0))
        lo_y, hi_y = float(0.5 * (1.0 + erf(-3.0 / np.sqrt(2.0)))), float(0.5 * (1.0 + erf(3.0 / np.sqrt(2.0))))
        pos_all, amp_all = [], []
        for a, b in zip(self.samples[:-1], self.samples[1:]):
            ta, xa, ya, sa, k = a
            tb, xb, yb, sb, _ = b
            seg = np.array([xb - xa, yb - ya])
            length = float(np.hypot(seg[0], seg[1]))
            if length <= 1e-9:
                continue
            along = seg / length
            across = np.array([-along[1], along[0]])
            rng = np.random.default_rng([self.seed, _RNG_WAKE, int(k)])
            u = (np.arange(m) + rng.uniform(0.05, 0.95, m)) / m
            eta_y = np.sqrt(2.0) * erfinv(2.0 * rng.uniform(lo_y, hi_y, m) - 1.0)
            xi_z = -np.log(1.0 - rng.uniform(1.0e-4, 1.0 - 1.0e-4, m) * z_mass)
            g = (rng.standard_normal(m) + 1j * rng.standard_normal(m)) / np.sqrt(2.0) if speckle else np.ones(m)
            tau = t - (ta + u * (tb - ta))
            alive = (tau >= 0.0) & (tau <= self.duration_s)
            speed = 0.5 * (sa + sb)
            w = self._width(tau, speed)
            h = self._depth_scale(tau)
            y_perp = 0.5 * w * eta_y
            z_rel = h * xi_z
            xy = np.array([xa, ya])[None, :] + (u * length)[:, None] * along[None, :] + y_perp[:, None] * across[None, :]
            pos = np.column_stack([xy, self.surface_z + z_rel])
            z_grid, sv_1, _ = _unit_void_depth_tables(frequency_hz, sound_speed, max_depth_m=float(np.max(z_rel)) + 1.0)
            u_over_pdf = (self.void_fraction_0 * np.exp(-np.maximum(tau, 0.0) / self.decay_time_s) * length
                          * (w * np.sqrt(0.5 * np.pi) * y_mass) * (h * z_mass))
            sigma = np.interp(z_rel, z_grid, sv_1) * u_over_pdf / m
            amp = np.where(alive, np.sqrt(np.maximum(sigma, 0.0)), 0.0) * g
            pos_all.append(pos)
            amp_all.append(amp)
        if not pos_all:
            return np.zeros((0, 3)), np.zeros(0, dtype=complex)
        return np.vstack(pos_all), np.concatenate(amp_all)


@dataclass
class _Asset:
    spec: AssetSpec
    buffers: list                       # one core.PoseRingBuffer per scatterer (point: 1, highlights: n)
    offsets: np.ndarray                 # [n, 3] body-frame offsets
    amplitudes: np.ndarray              # [n] complex amplitude at 1 m (10^(TS/20))
    source: object = None               # sim.sources.Source for a radiator
    wake: WakeRibbon | None = None
    first_tick: float | None = None
    last_tick: float | None = None
    removed_at: float | None = None


def _fork_scene(static: Scene) -> Scene:
    """A copy of `static` whose lists can grow without touching it (arrays are replaced, never written, by add_*)."""
    return dataclasses.replace(
        static, labels=list(static.labels), counts=list(static.counts), occluders=list(static.occluders),
        dynamic=list(static.dynamic), redrawn=list(static.redrawn), modifiers=list(static.modifiers),
        wakes=list(static.wakes), wake_slices=list(static.wake_slices))


def _resolve_backend(backend):
    if backend is None or (isinstance(backend, str) and backend == "auto"):
        return core.Backend.Cuda if core.cuda_available() else core.Backend.Host
    if isinstance(backend, str):
        name = backend.lower()
        table = {"host": core.Backend.Host, "cuda": core.Backend.Cuda}
        if hasattr(core.Backend, "Metal"):
            table["metal"] = core.Backend.Metal
        if name not in table:
            raise ValueError(f"backend {backend!r}: one of auto, {', '.join(table)}")
        return table[name]
    return backend


def _load_sonar(sonar_cfg) -> SonarModel:
    if isinstance(sonar_cfg, SonarModel):
        return sonar_cfg
    if isinstance(sonar_cfg, str):
        return SonarModel.load(sonar_cfg)
    if isinstance(sonar_cfg, dict) and "name" in sonar_cfg and set(sonar_cfg) <= {"name", "overrides"}:
        return SonarModel.load(sonar_cfg["name"], sonar_cfg.get("overrides"))
    if isinstance(sonar_cfg, dict):
        return SonarModel.from_config(copy.deepcopy(sonar_cfg))
    raise ValueError("sonar_cfg: a sonar name, {name, overrides}, a full sonar config mapping, or a SonarModel")


class RealtimeSimHost:
    """Stateful tick-driven simulation session (module docstring).

    sonar_cfg       sonar name, {"name", "overrides"}, a full sonar mapping, or a SonarModel
    environment_cfg the environment mapping `simulate_ping` takes (e.g. {"sound_speed": 1500.0}); `frame_origin_lla`
                    in it is written into every record's geometry
    deploy_cfg      optional mapping of the keyword defaults below (DEPLOY_KEYS); explicit keywords win
    static_scene    the static world (`Scene`), built once by the caller; never rebuilt or written here
    provider        propagation provider (`make_provider`; or a `QuantizedRaysProvider`), None: free field
    chain           LiveChain configuration mapping (None: records are published without processing)
    ping_interval_s automatic transmit period from the first tick (None: only `trigger_ping`)
    """

    def __init__(self, sonar_cfg, environment_cfg: dict | None = None, deploy_cfg: dict | None = None, *,
                 backend="auto", seed: int = 0, history_s: float = 45.0, static_scene: Scene | None = None,
                 provider=None, chain: dict | None = None, ping_interval_s: float | None = None,
                 stream_mode: str | None = None, chunk_duration_s: float | None = None,
                 chunk_overlap_s: float | None = None, noise_rms: float | None = None,
                 adc: bool | None = None, exact_ray_doppler: bool | None = None, ins_rate: float | None = None,
                 passive_in_pings: bool | None = None):
        deploy = dict(deploy_cfg or {})
        unknown = set(deploy) - set(DEPLOY_KEYS)
        if unknown:
            raise ValueError(f"deploy_cfg: unknown keys {sorted(unknown)} (known: {list(DEPLOY_KEYS)})")

        def pick(name, given, default):
            return given if given is not None else deploy.get(name, default)

        self.sonar = _load_sonar(sonar_cfg)
        self.environment = dict(environment_cfg or {})
        self.backend = _resolve_backend(backend)
        self.seed = int(seed)
        self.history_s = float(history_s)
        if not self.history_s > 0.0:
            raise ValueError("history_s must be > 0")
        self.static_scene = static_scene if static_scene is not None else Scene()
        self.provider = provider
        self.chain_cfg = pick("chain", chain, None)
        self.ping_interval_s = pick("ping_interval_s", ping_interval_s, None)
        if self.ping_interval_s is not None and not float(self.ping_interval_s) > 0.0:
            raise ValueError("ping_interval_s must be > 0")
        self.stream_mode = str(pick("stream_mode", stream_mode, "ping_complete"))
        if self.stream_mode not in STREAM_MODES:
            raise ValueError(f"stream_mode {self.stream_mode!r}: one of {STREAM_MODES}")
        self.chunk_duration_s = float(pick("chunk_duration_s", chunk_duration_s, 0.5))
        if not self.chunk_duration_s > 0.0:
            raise ValueError("chunk_duration_s must be > 0")
        self.chunk_overlap_s = float(pick("chunk_overlap_s", chunk_overlap_s, 0.05))
        if not 0.0 <= self.chunk_overlap_s < self.chunk_duration_s:
            raise ValueError("chunk_overlap_s must be >= 0 and shorter than chunk_duration_s")
        self.noise_rms = float(pick("noise_rms", noise_rms, 0.0))
        self.adc = bool(pick("adc", adc, True))
        # On by default inside the host (the task: exact 3-D Fermat reflector Doppler, D-377); opt-out here.
        self.exact_ray_doppler = bool(pick("exact_ray_doppler", exact_ray_doppler, True))
        self.ins_rate = float(pick("ins_rate", ins_rate, 0.0))
        self.passive_in_pings = bool(pick("passive_in_pings", passive_in_pings, False))
        self.static_scene_builds = 1                       # the static world is the caller's, built once
        self._probe = self.sonar.make_record(simulator.make_pose(), environment=simulator.resolve_environment(self.environment))
        if self.stream_mode == "gsfb_frames":
            s = self._probe.samples
            if s.kind != core.SampleKind.RealPassband or not self.adc:
                raise ValueError("stream_mode gsfb_frames needs a real passband sonar (receive.kind: real) with adc on")
        self._chunk_sonar = None
        if self.stream_mode == "passive_chunks":
            cfg = copy.deepcopy(self.sonar.config)
            n = self.sonar.sample_rate * self.chunk_duration_s
            if abs(n - round(n)) > 1e-6:
                raise ValueError("chunk_duration_s times the sample rate must be a whole number of samples")
            self._chunk_samples = int(round(n))
            self._overlap_samples = int(round(self.chunk_overlap_s * self.sonar.sample_rate))
            cfg["receive"]["window"] = {"start": 0.0, "samples": self._chunk_samples + self._overlap_samples}
            self._chunk_sonar = SonarModel.from_config(cfg)
        self.reset(self.seed)

    # -- lifecycle ------------------------------------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> None:
        """Forget every asset, pose, pending ping and the chain's state; keep the static world and the provider."""
        if seed is not None:
            self.seed = int(seed)
        self._own = core.PoseRingBuffer(self.history_s)
        self._assets: dict[str, _Asset] = {}
        self._retired: dict[str, _Asset] = {}
        self._pending: list = []
        self._next_tx: float | None = None
        self._requested: list = []
        self._sequence = 0
        self._t0: float | None = None
        self._last_t: float | None = None
        self._chain = None
        self._framer = None
        self._next_chunk = 0
        self._tail = None
        self.stats = {"ticks": 0, "pings": 0, "chunks": 0, "frames": 0, "unknown_asset_ticks": 0,
                      "synth_wall_s": 0.0, "chain_wall_s": 0.0}

    def close(self) -> None:
        if self._chain is not None and hasattr(self._chain, "close"):
            self._chain.close()
        self._chain = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def sim_time_s(self) -> float | None:
        return self._last_t

    @property
    def assets(self) -> dict:
        return {k: a.spec for k, a in self._assets.items()}

    def window_end_s(self) -> float:
        c = float(simulator.resolve_environment(self.environment).get("sound_speed", self.sonar.nominal_sound_speed))
        return window_end_s(self.sonar, c)

    # -- assets -----------------------------------------------------------------------------------------------------
    def upsert_asset(self, spec) -> None:
        """Register an asset, or replace the description of one already registered (its pose history is kept when
        the number of scatterers is unchanged). The static world is not touched."""
        spec = AssetSpec.from_any(spec)
        if spec.kind == "highlights":
            offsets = np.asarray(spec.shape_config["offsets_m"], dtype=float)
            ts = spec.shape_config.get("target_strength_db", spec.target_strength_db)
            amps = 10.0 ** (np.broadcast_to(np.asarray(ts, dtype=float), (len(offsets),)) / 20.0) + 0j
        elif spec.target_strength_db is not None:
            offsets = np.zeros((1, 3))
            amps = np.array([10.0 ** (float(spec.target_strength_db) / 20.0) + 0j])
        else:
            offsets = np.zeros((0, 3))
            amps = np.zeros(0, dtype=complex)
        old = self._assets.get(spec.asset_id)
        if old is not None and len(old.buffers) == len(offsets):
            buffers = old.buffers
        else:
            buffers = [core.PoseRingBuffer(self.history_s) for _ in range(len(offsets))]
        source = None
        track_buf = core.PoseRingBuffer(self.history_s) if old is None or old.source is None else old.source._host_buffer
        if spec.radiated_noise:
            from . import sources as source_models
            from .targets import HighlightTarget
            signals = spec.radiated_noise if isinstance(spec.radiated_noise, (list, tuple)) else [spec.radiated_noise]
            rng = np.random.default_rng([self.seed, _RNG_SOURCE, len(self._assets) + len(self._retired)])
            built = source_models.build_sources([{"label": spec.asset_id, "signal": [dict(s) for s in signals]}], rng)[0]

            def trajectory(t, buf=track_buf):
                p = buf.at(float(t))
                return np.asarray(p.position, dtype=float), np.asarray(p.rpy, dtype=float)

            built.track = HighlightTarget(trajectory=trajectory)
            built._host_buffer = track_buf
            source = built
        wake = None
        if spec.wake_config is not None:
            wake = old.wake if old is not None and old.wake is not None else WakeRibbon(
                spec.wake_config, seed=int(np.random.default_rng([self.seed, _RNG_WAKE, len(self._assets)]).integers(2**31 - 1)))
        asset = _Asset(spec, buffers, offsets, amps, source, wake,
                       None if old is None else old.first_tick, None if old is None else old.last_tick)
        self._assets[spec.asset_id] = asset
        self._retired.pop(spec.asset_id, None)

    def remove_asset(self, asset_id: str) -> None:
        """Despawn an asset. Pings already transmitted while it was present still contain it."""
        a = self._assets.pop(str(asset_id), None)
        if a is None:
            raise KeyError(f"remove_asset: no asset {asset_id!r}")
        a.removed_at = self._last_t
        self._retired[str(asset_id)] = a

    def set_environment(self, **update) -> None:
        """Merge `update` into the environment; pings transmitted from the next tick on use it."""
        self.environment.update(update)

    def trigger_ping(self, waveform_override: dict | None = None) -> None:
        """Transmit at the next tick (with an optional `transmit.waveform` override for that ping only)."""
        if self.stream_mode == "passive_chunks":
            raise ValueError("trigger_ping: the host is in passive_chunks mode (no transmissions)")
        self._requested.append(None if waveform_override is None else dict(waveform_override))

    # -- the tick ---------------------------------------------------------------------------------------------------
    def on_tick(self, sim_time_s: float, ownship, assets: dict | None = None, *, env_update: dict | None = None) -> list:
        """Advance the world to `sim_time_s`; returns the events completed by this tick (module docstring)."""
        t = float(sim_time_s)
        if not math.isfinite(t):
            raise ValueError("on_tick: sim_time_s must be finite")
        if self._last_t is not None and t < self._last_t:
            raise ValueError(f"on_tick: sim time went back from {self._last_t} to {t}")
        if self._t0 is None:
            self._t0 = t
            if self.ping_interval_s is not None and self.stream_mode != "passive_chunks":
                self._next_tx = t
        own = TickState.from_any(ownship, t)
        self._own.push_state(t, position=own.position_ned, rpy=own.rpy_rad, velocity=own.velocity_ned,
                             rates=own.rates_rad_s)
        if self.provider is not None and hasattr(self.provider, "note_ownship"):
            self.provider.note_ownship(own.position_ned[2], own.velocity_ned[2])
        for asset_id, state in (assets or {}).items():
            a = self._assets.get(str(asset_id))
            if a is None:
                self.stats["unknown_asset_ticks"] += 1
                continue
            self._push_asset(a, TickState.from_any(state, t))
        if env_update:
            self.set_environment(**env_update)
        self._last_t = t
        self.stats["ticks"] += 1
        events: list = []
        if self.stream_mode == "passive_chunks":
            events.extend(self._run_chunks(t))
        else:
            self._schedule(t)
            events.extend(self._complete(t))
            if self.stream_mode == "gsfb_frames" and self._framer is not None:
                frames = self._framer.advance(int(math.floor((t - self._t0) * self.sonar.sample_rate + 1e-9)))
                if frames:
                    self.stats["frames"] += len(frames)
                    events.append(PublishedEvent("gsfb_frames", t, frames=frames))
        self._drop_retired()
        return events

    def _push_asset(self, a: _Asset, s: TickState) -> None:
        if a.first_tick is None:
            a.first_tick = s.t_s
        a.last_tick = s.t_s
        rot = np.asarray(core.rotation_ned(*s.rpy_rad))
        omega = np.asarray(s.rates_rad_s)
        p0 = np.asarray(s.position_ned)
        v0 = np.asarray(s.velocity_ned)
        for buf, r_b in zip(a.buffers, a.offsets):
            if np.any(r_b):
                pos = p0 + rot @ r_b
                vel = v0 + rot @ np.cross(omega, r_b)   # Euler rates as body rates: small-angle approximation (ours)
            else:
                pos, vel = p0, v0
            buf.push_state(s.t_s, position=tuple(pos), rpy=s.rpy_rad, velocity=tuple(vel), rates=s.rates_rad_s)
        if a.source is not None:
            a.source._host_buffer.push_state(s.t_s, position=s.position_ned, rpy=s.rpy_rad, velocity=s.velocity_ned,
                                             rates=s.rates_rad_s)
        if a.wake is not None:
            a.wake.append(s.t_s, s.position_ned, s.velocity_ned)

    def _drop_retired(self) -> None:
        if not self._retired:
            return
        needed = {aid for p in self._pending for aid in p["assets"]}
        for aid in [k for k in self._retired if k not in needed]:
            del self._retired[aid]

    # -- active pings ---------------------------------------------------------------------------------------------
    def _schedule(self, t: float) -> None:
        txs = []
        while self._next_tx is not None and t >= self._next_tx - 1e-9:
            txs.append((self._next_tx, None))
            self._next_tx += float(self.ping_interval_s)
        for override in self._requested:
            txs.append((t, override))
        self._requested = []
        for t_tx, override in sorted(txs, key=lambda x: x[0]):
            sonar = self.sonar
            if override:
                cfg = copy.deepcopy(self.sonar.config)
                cfg["transmit"]["waveform"].update(override)
                sonar = SonarModel.from_config(cfg)
            env = dict(self.environment)
            c = float(simulator.resolve_environment(env).get("sound_speed", sonar.nominal_sound_speed))
            present = [aid for aid, a in self._assets.items() if a.first_tick is not None and a.first_tick <= t_tx + 1e-9]
            ping = {"sequence": self._sequence, "t_tx": float(t_tx), "t_end": float(t_tx) + window_end_s(sonar, c),
                    "sonar": sonar, "environment": env, "assets": present}
            self._sequence += 1
            if self.stream_mode == "gsfb_frames":
                if self._framer is None:
                    from ..sources.flank_stream import CausalStreamFramer
                    s = self._probe.samples
                    self._framer = CausalStreamFramer(s.n_channels, s.sample_rate,
                                                      adc_full_scale=float(self._probe.metadata.adc_full_scale),
                                                      start_ns=int(round(self._t0 * 1e9)))
                fs = sonar.sample_rate
                tx_sample = int(round((ping["t_tx"] - self._t0) * fs))
                ping["ping_index"] = self._framer.transmit(tx_sample)
                start, _ = sonar.window(c)
                self._framer.hold(ping["ping_index"], tx_sample + int(round(start * fs)))
            self._pending.append(ping)

    def _complete(self, t: float) -> list:
        out = []
        ready = [p for p in self._pending if t >= p["t_end"] - 1e-9]
        for p in ready:
            self._pending.remove(p)
            out.append(self._synthesise_ping(p, t))
        return out

    def build_ping_scene(self, t_tx: float, asset_ids) -> tuple[Scene, dict]:
        """The ping's scene (static world fork + dynamic scatterers at t_tx + wake ribbons) and its pose buffers."""
        scene = _fork_scene(self.static_scene)
        tbufs = {}
        c = float(simulator.resolve_environment(self.environment).get("sound_speed", self.sonar.nominal_sound_speed))
        for aid in asset_ids:
            a = self._assets.get(aid) or self._retired.get(aid)
            if a is None:
                continue
            for buf, amp in zip(a.buffers, a.amplitudes):
                p = buf.at(float(t_tx))
                tbufs[len(scene)] = buf
                scene.add_points(np.asarray(p.position, dtype=float), amp, np.asarray(p.velocity, dtype=float),
                                 label=f"asset:{aid}")
            if a.wake is not None:
                pos, amp = a.wake.scatterers_at(float(t_tx), self.sonar.center_frequency, c)
                if len(pos):
                    scene.add_points(pos, amp, (0.0, 0.0, 0.0), label=f"wake:{aid}")
        return scene, tbufs

    def _sources_for(self, asset_ids=None) -> list:
        ids = list(self._assets) if asset_ids is None else asset_ids
        out = []
        for aid in ids:
            a = self._assets.get(aid) or self._retired.get(aid)
            if a is not None and a.source is not None and a.first_tick is not None:
                out.append(a.source)
        return out

    def _synthesise_ping(self, p: dict, t_now: float) -> PublishedEvent:
        w0 = time.perf_counter()
        scene, tbufs = self.build_ping_scene(p["t_tx"], p["assets"])
        sources = self._sources_for(p["assets"]) if self.passive_in_pings else None
        rec = simulator.simulate_ping(
            p["sonar"], None, scene, environment=p["environment"], provider=self.provider, sequence=p["sequence"],
            time_ns=int(round(p["t_tx"] * 1e9)), scenario_time=p["t_tx"], noise_rms=self.noise_rms, adc=self.adc,
            rng=np.random.default_rng([self.seed, _RNG_PING, p["sequence"]]), backend=self.backend,
            exact_ray_doppler=self.exact_ray_doppler, ownship_pose_buffer=self._own,
            target_pose_buffers=tbufs or None, ins_rate=self.ins_rate, sources=sources or None)
        w1 = time.perf_counter()
        if self._framer is not None and "ping_index" in p:
            self._framer.place(p["ping_index"], rec)
        report = None
        if self.chain_cfg is not None:
            if self._chain is None:
                from ..live import LiveChain
                self._chain = LiveChain(self.chain_cfg)
            report = self._chain.process(rec)
        w2 = time.perf_counter()
        self.stats["pings"] += 1
        self.stats["synth_wall_s"] += w1 - w0
        self.stats["chain_wall_s"] += w2 - w1
        own = self._own.at(p["t_tx"])
        return PublishedEvent("ping", t_now, sequence=p["sequence"], t_tx=p["t_tx"], t_window_end=p["t_end"],
                              record=rec, report=report, ownship_ned=tuple(float(v) for v in own.position),
                              timing_ms={"synthesis": 1e3 * (w1 - w0), "chain": 1e3 * (w2 - w1)},
                              assets=list(p["assets"]))

    # -- passive chunks ---------------------------------------------------------------------------------------------
    def _run_chunks(self, t: float) -> list:
        """Back-to-back listening chunks. Chunk k covers [k T, (k + 1) T) after the first tick; it is synthesised over
        [k T, (k + 1) T + overlap) and published once the sim clock passes (k + 1) T + overlap. Its first `overlap`
        samples are crossfaded with the previous synthesis's extra tail (raised-cosine weights summing to one; ours),
        so deterministic lines are untouched and the independently drawn broadband noise of the two syntheses meets
        without a step. Over the overlap that noise's variance dips to half at the midpoint (w^2 + (1 - w)^2)."""
        from . import receiver
        out = []
        fs = self.sonar.sample_rate
        n, ov = self._chunk_samples, self._overlap_samples
        while True:
            k = self._next_chunk
            t_start = self._t0 + k * n / fs
            t_end = self._t0 + (k + 1) * n / fs
            if t < t_end + ov / fs - 1e-9:
                break
            w0 = time.perf_counter()
            rec = simulator.simulate_ping(
                self._chunk_sonar, None, Scene(), environment=dict(self.environment), provider=self.provider,
                sequence=k, time_ns=int(round(t_start * 1e9)), scenario_time=t_start, noise_rms=self.noise_rms,
                adc=False, rng=np.random.default_rng([self.seed, _RNG_CHUNK, k]), backend=self.backend,
                transmit=False, sources=self._sources_for() or None, ownship_pose_buffer=self._own,
                ins_rate=self.ins_rate)
            arr = np.asarray(rec.samples.array)
            body = arr[:, :n].copy()
            if ov and self._tail is not None:
                w = 0.5 - 0.5 * np.cos(np.pi * (np.arange(ov) + 0.5) / ov)
                body[:, :ov] = ((1.0 - w) * self._tail + w * body[:, :ov]).astype(body.dtype)
            self._tail = arr[:, n:n + ov].copy() if ov else None
            if self.adc:
                body = receiver.apply_adc(rec, body)
            s = rec.samples
            kind = s.kind
            s.array = body
            s.kind = kind
            rec.samples = s
            w1 = time.perf_counter()
            self._next_chunk += 1
            self.stats["chunks"] += 1
            self.stats["synth_wall_s"] += w1 - w0
            own = self._own.at(t_start)
            out.append(PublishedEvent("passive_chunk", t, sequence=k, t_tx=t_start, t_window_end=t_end, record=rec,
                                      ownship_ned=tuple(float(v) for v in own.position),
                                      timing_ms={"synthesis": 1e3 * (w1 - w0)}, assets=list(self._assets)))
        return out
