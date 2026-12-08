"""Depth-quantised, thread-safe, bounded cache of a grid eigenray provider for a real-time tick host (RTSIM-3,
sonar-eau0; opt-in, nothing else uses it).

A grid provider of the `eigenray` tier (`own_rays.OwnRaysProvider`, `bellhop.BellhopProvider`) traces one range-depth
arrival grid per source depth (`arrivals_for(z)`, cached per centimetre without bound). A tick-driven host whose ownship
heaves, dives and climbs asks for a new source depth almost every ping, and each new depth costs a full ray-grid
build (0.1 s to seconds) on the tick thread. `QuantizedRaysProvider` wraps such a provider:

1. Source depths are snapped to bins of `dz_quantum` (0.5 m by default; ours): every source inside a bin uses the
   bin centre's arrival grid. The key also carries a hash of the sound-speed profile and an optional bathymetry
   sector key, so a changed environment never reuses a stale grid.
2. The delay of each arrival is corrected from the bin centre to the true source depth to first order through the
   local vertical slowness at the source: delta_tau = -(z_src - z_bin) sin(theta_launch) / c(z_src), with z down and
   theta_launch the launch angle below horizontal (ours; the same first-order correction BellhopProvider already
   applies at the receiver end from the grid node to the point, `bellhop.py`). Launch and arrival directions,
   amplitudes and bounce counts are the bin centre's. The residual is second order in the depth offset: at most
   (dz_quantum / 2)^2 cos^2(theta) / (2 c R) seconds for a straight ray of length R (ours).
3. The cache is bounded (`max_entries`, least-recently-used grids are dropped from the wrapped provider's own
   cache as well) and guarded by a lock, so several threads may ask at once.
4. When the ownship moves vertically faster than `prewarm_vz_m_s` (0.05 m/s; ours), `note_ownship` builds the next
   bin in the direction of motion on a background thread (`ThreadPoolExecutor(max_workers=1)`), so the tick loop
   finds the grid ready instead of building it. A request for a bin being built waits for that build (it is never
   built twice).

Anything not about the eigenrays of a moved source (reverberation over relief, per-bearing sections) is passed to the
wrapped provider unchanged through attribute access. A provider without `arrivals_for` (the image-source, refracted or
free-field tiers) gains nothing from depth quantisation: `QuantizedRaysProvider` refuses it.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

DEFAULT_DZ_QUANTUM_M = 0.5
DEFAULT_MAX_ENTRIES = 16
DEFAULT_PREWARM_VZ_M_S = 0.05


def ssp_hash(env) -> str:
    """Short hash of what an arrival grid depends on in an `OceanEnvironment` (profile, section, depth, bottom)."""
    h = hashlib.sha1()
    for name in ("depth", "sound_speed", "ssp_depth", "ssp_speed", "ssp_range", "ssp_speed_by_range", "bathymetry",
                 "bottom_speed", "bottom_density", "bottom_attenuation"):
        v = getattr(env, name, None)
        h.update(name.encode())
        if v is None:
            h.update(b"none")
        else:
            h.update(np.ascontiguousarray(np.asarray(v, dtype=float)).tobytes())
    return h.hexdigest()[:16]


class QuantizedRaysProvider:
    """Wrap a grid eigenray provider with depth bins, an LRU bound, a lock and background pre-warming (module docstring).

    `provider`: a provider with `arrivals_for(source_depth)`, `_cache` and `eigenrays(source, points)`.
    `sector_key`: optional hashable naming the bathymetry sector the grid is valid for (part of every key).
    """

    def __init__(self, provider, *, dz_quantum: float = DEFAULT_DZ_QUANTUM_M, max_entries: int = DEFAULT_MAX_ENTRIES,
                 prewarm_vz_m_s: float = DEFAULT_PREWARM_VZ_M_S, sector_key=None, background: bool = True):
        if not hasattr(provider, "arrivals_for") or not hasattr(provider, "_cache"):
            raise TypeError("QuantizedRaysProvider: the provider has no arrival grid per source depth (arrivals_for); "
                            "depth quantisation is for the eigenray tier's grid providers")
        if not (float(dz_quantum) > 0.0 and np.isfinite(float(dz_quantum))):
            raise ValueError("QuantizedRaysProvider: dz_quantum must be finite and > 0")
        if int(max_entries) < 1:
            raise ValueError("QuantizedRaysProvider: max_entries must be >= 1")
        self.inner = provider
        self.dz_quantum = float(dz_quantum)
        self.max_entries = int(max_entries)
        self.prewarm_vz_m_s = float(prewarm_vz_m_s)
        self.sector_key = sector_key
        self._lock = threading.RLock()
        self._lru: OrderedDict = OrderedDict()          # key -> provider cache key (rounded depth)
        self._pending: dict = {}                        # key -> Future of a background build
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="own-rays-prewarm") if background else None
        self.stats = {"hits": 0, "misses": 0, "waited": 0, "prewarms": 0, "evictions": 0}

    # -- keys ---------------------------------------------------------------------------------------------------------
    def bin_of(self, z: float) -> int:
        return int(np.floor(float(z) / self.dz_quantum + 0.5))

    def bin_depth(self, b: int) -> float:
        return round(float(b) * self.dz_quantum, 2)

    def key_of(self, b: int):
        env = getattr(self.inner, "env", None)
        return (int(b), self.sector_key, ssp_hash(env) if env is not None else None)

    # -- the grid -----------------------------------------------------------------------------------------------------
    def _build(self, key, depth: float):
        self.inner.arrivals_for(depth)
        return depth

    def _ensure(self, b: int) -> float:
        """Make sure bin `b`'s grid is in the wrapped provider's cache; returns the bin centre depth."""
        key = self.key_of(b)
        depth = self.bin_depth(b)
        with self._lock:
            if key in self._lru:
                self._lru.move_to_end(key)
                self.stats["hits"] += 1
                return depth
            fut = self._pending.get(key)
        if fut is not None:
            fut.result()                                  # a background build of this bin: wait for it, never build twice
            with self._lock:
                self.stats["waited"] += 1
                self._pending.pop(key, None)
                self._admit(key, depth)
            return depth
        with self._lock:
            self.stats["misses"] += 1
            self._build(key, depth)
            self._admit(key, depth)
        return depth

    def _admit(self, key, depth: float) -> None:
        self._lru[key] = depth
        self._lru.move_to_end(key)
        while len(self._lru) > self.max_entries:
            old_key, old_depth = self._lru.popitem(last=False)
            if not any(d == old_depth for d in self._lru.values()):
                self.inner._cache.pop(round(float(old_depth), 2), None)
            self.stats["evictions"] += 1

    def prewarm(self, z: float) -> Future | None:
        """Build the grid of the bin holding depth `z` in the background (None when cached, building or no executor)."""
        b = self.bin_of(z)
        key = self.key_of(b)
        with self._lock:
            if key in self._lru or key in self._pending:
                return self._pending.get(key)
            if self._executor is None:
                return None
            fut = self._executor.submit(self._build, key, self.bin_depth(b))
            self._pending[key] = fut
            self.stats["prewarms"] += 1
            fut.add_done_callback(lambda f, k=key, d=self.bin_depth(b): self._done(k, d, f))
            return fut

    def _done(self, key, depth: float, fut: Future) -> None:
        with self._lock:
            if self._pending.get(key) is fut and fut.exception() is None:
                self._pending.pop(key, None)
                self._admit(key, depth)

    def note_ownship(self, z: float, vz: float) -> Future | None:
        """Tick hook: when the ownship moves vertically faster than `prewarm_vz_m_s`, pre-warm the next bin ahead."""
        if abs(float(vz)) <= self.prewarm_vz_m_s:
            return None
        b = self.bin_of(z) + (1 if vz > 0.0 else -1)
        return self.prewarm(self.bin_depth(b))

    def cached_bins(self) -> list[float]:
        with self._lock:
            return sorted(self._lru.values())

    # -- the provider interface -------------------------------------------------------------------------------------
    def eigenrays(self, source, points):
        """The wrapped provider's eigenrays from the bin centre, delays corrected to the true source depth (docstring)."""
        source = np.asarray(source, dtype=float)
        z = float(source[2])
        depth = self._ensure(self.bin_of(z))
        moved = source.copy()
        moved[2] = depth
        out = self.inner.eigenrays(moved, points)
        dz = z - depth
        if dz != 0.0:
            env = getattr(self.inner, "env", None)
            c_src = float(env.speed_at(z)) if env is not None and hasattr(env, "speed_at") else float(out.sound_speed)
            out.delay = np.where(out.valid, out.delay - dz * out.launch[..., 2] / c_src, out.delay)
            out.sound_speed = c_src
        return out

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def __getattr__(self, name):
        # Only reached for names this wrapper does not define: everything else is the wrapped provider's.
        inner = self.__dict__.get("inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)
