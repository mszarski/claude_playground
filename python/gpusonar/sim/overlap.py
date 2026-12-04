"""Echo synthesis on a device while the CPU works out the reverberation (sonar-0kor).

On a device backend (CUDA, Metal) the echo kernel keeps the GPU busy for most of a long-range ping while the CPU
waits, and then the reverberation's power setup keeps the CPU busy while the GPU waits. Here the synthesis call
(which releases the GIL) runs on a worker thread while the calling thread works out every reverberation item's power
setup (no random draws: sim/reverb.py `add_reverberation(prepared=...)`), then each item's series in item order
(the random draws, on the calling thread, in the same order as before); the series are added to the record only
after the echoes are in, one item after another, by the same expression `samples + series` as before. The record is
therefore the same, bit for bit, as the one made in turn: the same operations on the same numbers in the same order.
tests/python/test_stage_timer.py holds it on the host backend, where the overlap is switched on for the test.

Used only where it cannot change anything or anyone else's work: not on the host backend (its OpenMP threads already
use every core: the overlap would only take one from them), not while `taps.sim_capture` records the stages (the
`echoes` tap reads the samples before the reverberation), not with a basin tail (it reads the echoes), not for a
sampled pulse (another synthesis path), and only when a reverberation item follows. GPUSONAR_SIM_OVERLAP=0 switches
it off. On Metal it is off unless GPUSONAR_SIM_OVERLAP=1 (never run on Apple hardware: `ASK_FIRST` below). The stage timers then show the synthesis's own seconds as detail `echo_synthesis.synthesize_into`, the items'
series as the stage `reverberation_series` (on CUDA it holds the wait for the kernel: the device runs one thing at a
time on its default stream) and what is left of the wait as the stage `echo_synthesis_wait`.
"""

from __future__ import annotations

import os
import threading
import time

from .. import _gpusonar as core
from . import stage_timer as _timer

# Backends the overlap is used on (the host's OpenMP threads already take every core).
BACKENDS = {getattr(core.Backend, name) for name in ("Cuda", "Metal") if hasattr(core.Backend, name)}

# Backends where the overlap is used only when GPUSONAR_SIM_OVERLAP=1 asks for it. Metal: two threads using the Metal
# backend at once has never been run on Apple hardware (docs/METAL.md), so it is not the default there until it has.
ASK_FIRST = {getattr(core.Backend, name) for name in ("Metal",) if hasattr(core.Backend, name)}

_local = threading.local()


def enabled(backend, provider, transmit: bool, items) -> bool:
    """Whether this ping's synthesis may run beside its reverberation (see the module docstring)."""
    switch = os.environ.get("GPUSONAR_SIM_OVERLAP", "").strip().lower()
    if switch in ("0", "false", "no", "off"):
        return False
    if backend in ASK_FIRST and switch not in ("1", "true", "yes", "on"):
        return False
    from .. import taps
    return (backend in BACKENDS and transmit and bool(items) and taps._sim["dir"] is None
            and getattr(provider, "basin", None) is None)


class _Pending:
    def __init__(self, fn, args, kwargs):
        self.error = None
        self.seconds = 0.0
        self.prepared = []                 # functions making each reverberation item's series, in item order

        def run():
            t = time.perf_counter()
            try:
                fn(*args, **kwargs)
            except BaseException as e:     # re-raised on the calling thread by finish()
                self.error = e
            self.seconds = time.perf_counter() - t

        self.thread = threading.Thread(target=run, name="gpusonar-synthesis", daemon=True)
        self.thread.start()


def start(fn, *args, **kwargs) -> None:
    """Run `fn(*args, **kwargs)` (core.synthesize_into) on a worker thread; `finish` joins it."""
    _abandon()
    _local.pending = _Pending(fn, args, kwargs)


def prepared():
    """The list add_reverberation appends its series functions to while a synthesis is pending, else None (as before)."""
    p = getattr(_local, "pending", None)
    return None if p is None else p.prepared


def finish(record) -> None:
    """Make each item's series in order, wait for the synthesis, then add the series in order; nothing when none is
    pending."""
    p = getattr(_local, "pending", None)
    if p is None:
        return
    try:
        outs = [make() for make in p.prepared]
    finally:
        _local.pending = None
        p.thread.join()
    _timer.lap("reverberation_series")
    if p.error is not None:
        raise p.error
    _timer.add("echo_synthesis.synthesize_into", p.seconds)
    _timer.lap("echo_synthesis_wait")
    for out in outs:
        add_series(record, out)


def add_series(record, out) -> None:
    """record.samples += out, as sim/reverb.py add_reverberation adds an item's series."""
    s = record.samples
    x = s.array + out.astype(s.array.dtype)
    kind = s.kind
    s.array = x
    s.kind = kind
    record.samples = s


def _abandon() -> None:
    """A pending synthesis left by a ping that raised: wait for it and drop it."""
    p = getattr(_local, "pending", None)
    if p is not None:
        _local.pending = None
        p.thread.join()
