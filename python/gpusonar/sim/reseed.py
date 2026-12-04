"""The echo kernel's HFM phase re-seed interval (sonar-td8u).

The kernel (libs/sim/include/sonar/sim/synth_kernel.hpp, synth_metal.metal) puts the phase of a hyperbolic sweep (HFM)
exactly every `interval` samples and steps it by a recurrence in between (docs/PHYSICS_NOTES.md Sec. 48). The default is
per backend and is set in ONE place, C++ `sim::hfm_reseed_default` (read here through `core.synth_hfm_reseed_default`):
8 on host and CUDA, 4 on Metal (the owner, 2026-12-04: "yes 8 for cpu and cuda, metal stays at 4"). Until then every
backend used 4 (D-283 to D-335); 4 is still selectable and makes those records again.

A scenario's `synthesis.hfm_reseed_interval` or `simulate_ping(hfm_reseed_interval=)` overrides it on every backend for
every kernel call of the ping: the two-way echoes, `cross_ping`, one-way `sources`, the direct arrival and a basin's
own-ping pulse. simulate_ping sets the ping's value with `ping(...)`; sim/sources.py reads it with `kw()`.
"""
from __future__ import annotations

import contextlib
import contextvars

import numpy as np

from .. import _gpusonar as core

INTERVALS = (1, 2, 4, 8, 16)
LEGACY = 4                      # every backend's interval before the owner's decision of 2026-12-04

# The interval given for the ping being simulated (None: the backend's default). A context variable, so that pings
# simulated in other threads keep their own.
_ping: contextvars.ContextVar = contextvars.ContextVar("gpusonar_hfm_reseed", default=None)


def check(value, where: str = "synthesis.hfm_reseed_interval") -> int | None:
    """None, or the interval as an int: a power of two from 1 to 16 (C++ `sim::hfm_reseed_interval_valid`); anything
    else is refused here, before a run starts."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer, float)) or float(value) != int(value) \
            or int(value) not in INTERVALS:
        raise ValueError(f"{where}: {value!r} is not an HFM re-seed interval; give one of "
                         f"{', '.join(map(str, INTERVALS))} samples (absent: the backend's default, "
                         f"8 on host and CUDA, 4 on Metal)")
    return int(value)


def default(backend) -> int:
    """The interval the kernel uses on `backend` when none is given (C++ sim::hfm_reseed_default)."""
    from . import engine as _engine
    return int(_engine.call("synth_hfm_reseed_default", backend))


def used(interval: int | None, backend) -> int:
    """The interval a kernel call on `backend` uses: the given one, else the backend's default."""
    return int(interval) if interval is not None else default(backend)


@contextlib.contextmanager
def ping(interval: int | None):
    """Make `interval` the one every kernel call of this ping takes (None: the backend's default)."""
    token = _ping.set(interval)
    try:
        yield
    finally:
        _ping.reset(token)


def kw(interval: int | None = None) -> dict:
    """The keyword for core.synthesize_into: `interval`, else the ping's; nothing at all when neither is set (the
    kernel then takes the backend's default)."""
    n = interval if interval is not None else _ping.get()
    return {} if n is None else {"hfm_reseed_interval": int(n)}
