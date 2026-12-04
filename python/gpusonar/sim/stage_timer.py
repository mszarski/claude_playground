"""Opt-in wall-clock stage timers for the simulator (sonar-0kor): where a ping's time goes.

Off by default, and then nothing is measured and nothing a record holds changes: every hook below returns at
its first line when no collection is active (one attribute read). Switch it on with

    GPUSONAR_SIM_TIMINGS=1                      # run_scenario attaches `timings` to its result
    with stage_timer.collect() as t: ...        # or around any simulate_ping / run_scenario call; t.as_dict()

What is measured (time.perf_counter, the calling thread's wall clock):
- per ping, `stages`: consecutive laps that partition the ping's wall time exactly (`lap(name)` closes the lap
  that began at the previous mark), so `sum(stages) == wall_s` by construction; the last lap is `other`;
- per ping, `detail`: nested sections timed with their own clock (`section(name)`), each inside one lap, e.g.
  the Bellhop program and the arrivals reader inside the lap that first asked for eigenrays, or the C++/CUDA
  sum inside the reverberation lap. Detail seconds are a split of a lap, not added to it;
- per run, `run`: laps of run_scenario outside the pings (setup, provider, scene, writing), and `pings_s`.

Concurrency: the simulator's stages run one after another on the calling thread. Inside a stage other threads
work while the caller waits (OpenMP in the C++ host synthesis and reverberation sum, parallel_normal's threads
for the reverberation draws, the CUDA or Metal device), so a stage's wall time includes them and no two
stages overlap. A device kernel is synchronous with its call (results are copied back before it returns).
"""

from __future__ import annotations

import contextlib
import os
import time

ENV = "GPUSONAR_SIM_TIMINGS"

_active: "Collection | None" = None
_clock = time.perf_counter


def requested() -> bool:
    """True when GPUSONAR_SIM_TIMINGS asks for timings (1, true, yes, on)."""
    return os.environ.get(ENV, "").strip().lower() in ("1", "true", "yes", "on")


def active() -> bool:
    return _active is not None


class Collection:
    """What one collection measured: pings in order, and the run's own laps."""

    def __init__(self):
        self.pings: list[dict] = []
        self.run: dict[str, float] = {}
        self.run_detail: dict[str, float] = {}
        self._ping = None            # the open ping: {"t0", "mark", "stages", "detail"}
        self._run_mark = None
        self._run_t0 = None
        self.prefix = None           # detail names are prefixed with this (`prefix`)
        self._depth = 0              # a simulate_ping inside a ping (none today) is timed as part of the outer one

    # --- run level -------------------------------------------------------------------------------------------
    def run_begin(self):
        self._run_t0 = self._run_mark = _clock()

    def run_lap(self, name: str):
        if self._run_mark is None:
            return
        now = _clock()
        self.run[name] = self.run.get(name, 0.0) + (now - self._run_mark)
        self._run_mark = now

    def run_end(self):
        if self._run_t0 is None:
            return
        self.run_lap("other")
        self.run["wall_s"] = sum(v for k, v in self.run.items() if k != "wall_s")
        self._run_t0 = self._run_mark = None

    # --- ping level ------------------------------------------------------------------------------------------
    def ping_begin(self):
        self._depth += 1
        if self._depth > 1:
            return
        now = _clock()
        if self._run_mark is not None:            # the run's time up to here (between pings: `between_pings`)
            self.run_lap("between_pings" if self.pings else "before_first_ping")
        self._ping = {"t0": now, "mark": now, "stages": {}, "detail": {}}

    def lap(self, name: str):
        p = self._ping
        if p is None:
            return
        now = _clock()
        p["stages"][name] = p["stages"].get(name, 0.0) + (now - p["mark"])
        p["mark"] = now

    def ping_end(self):
        self._depth = max(self._depth - 1, 0)
        p = self._ping
        if p is None or self._depth > 0:
            return
        self.lap("other")
        end = p["mark"]
        self.pings.append({"wall_s": end - p["t0"], "stages": p["stages"], "detail": p["detail"]})
        self._ping = None
        if self._run_mark is not None:
            self.run["pings_s"] = self.run.get("pings_s", 0.0) + (end - p["t0"])
            self._run_mark = end

    def add(self, name: str, seconds: float):
        if self.prefix:
            name = f"{self.prefix}/{name}"
        target = self._ping["detail"] if self._ping is not None else self.run_detail
        target[name] = target.get(name, 0.0) + float(seconds)

    def as_dict(self) -> dict:
        """Plain numbers (s): {"pings": [{"wall_s", "stages", "detail"}], "run": {...}, "run_detail": {...}}."""
        rnd = lambda d: {k: round(v, 6) for k, v in d.items()}            # noqa: E731
        return {"pings": [{"wall_s": round(p["wall_s"], 6), "stages": rnd(p["stages"]), "detail": rnd(p["detail"])}
                          for p in self.pings],
                "run": rnd(self.run), "run_detail": rnd(self.run_detail)}


@contextlib.contextmanager
def collect():
    """Collect timings of whatever simulates inside the block (nested: the outer collection keeps them)."""
    global _active
    if _active is not None:
        yield _active
        return
    _active = Collection()
    try:
        yield _active
    finally:
        _active = None


# --- hooks the simulator calls (each returns at once when off) ---------------------------------------------------
def lap(name: str) -> None:
    if _active is not None:
        _active.lap(name)


def ping_begin() -> None:
    if _active is not None:
        _active.ping_begin()


def ping_end() -> None:
    if _active is not None:
        _active.ping_end()


def run_begin() -> None:
    if _active is not None:
        _active.run_begin()


def run_end() -> None:
    if _active is not None:
        _active.run_end()


def run_lap(name: str) -> None:
    if _active is not None:
        _active.run_lap(name)


def add(name: str, seconds: float) -> None:
    if _active is not None:
        _active.add(name, seconds)


def start():
    """A start time for `stop`, or None when off (a one-line pair that needs no indented block)."""
    return _clock() if _active is not None else None


def stop(name: str, t0) -> None:
    if t0 is not None and _active is not None:
        _active.add(name, _clock() - t0)


def prefix(name: str | None) -> None:
    """Detail recorded from here on is named `name/...` (None: no prefix); the reverberation items use it."""
    if _active is not None:
        _active.prefix = name


class _Section:
    __slots__ = ("name", "t0")

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t0 = _clock()
        return self

    def __exit__(self, *exc):
        if _active is not None:
            _active.add(self.name, _clock() - self.t0)
        return False


_NULL = contextlib.nullcontext()


def section(name: str):
    """A nested section with its own clock (a split of the lap it falls in); a shared no-op when off."""
    return _NULL if _active is None else _Section(name)


def summarise(timings: dict, skip_first: bool = True) -> dict:
    """Per stage and detail: first ping's seconds, and the median of the later pings (or of all when one)."""
    import numpy as np
    pings = timings.get("pings", [])
    if not pings:
        return {}
    later = pings[1:] if skip_first and len(pings) > 1 else pings
    keys_s = list(dict.fromkeys(k for p in pings for k in p["stages"]))
    keys_d = list(dict.fromkeys(k for p in pings for k in p["detail"]))
    med = lambda xs: float(np.median(xs)) if xs else 0.0                 # noqa: E731
    out = {"wall_s": {"first": pings[0]["wall_s"], "later_median": med([p["wall_s"] for p in later])},
           "stages": {k: {"first": pings[0]["stages"].get(k, 0.0), "later_median": med([p["stages"].get(k, 0.0) for p in later])}
                      for k in keys_s},
           "detail": {k: {"first": pings[0]["detail"].get(k, 0.0), "later_median": med([p["detail"].get(k, 0.0) for p in later])}
                      for k in keys_d}}
    return out


def table(timings: dict) -> str:
    """A plain text table of `summarise`: seconds and share of the ping's wall time."""
    s = summarise(timings)
    if not s:
        return "(no pings timed)"
    w1, wl = s["wall_s"]["first"], s["wall_s"]["later_median"]
    lines = [f"{'stage':44s} {'first s':>9s} {'%':>6s} {'later s':>9s} {'%':>6s}"]
    pct = lambda x, w: 100.0 * x / w if w > 0 else 0.0                     # noqa: E731
    for k, v in s["stages"].items():
        lines.append(f"{k:44s} {v['first']:9.3f} {pct(v['first'], w1):6.1f} {v['later_median']:9.3f} {pct(v['later_median'], wl):6.1f}")
    lines.append(f"{'ping wall (sum of the stages)':44s} {w1:9.3f} {100.0:6.1f} {wl:9.3f} {100.0:6.1f}")
    if s["detail"]:
        lines.append("detail (inside the stages; not added to them):")
        for k, v in s["detail"].items():
            lines.append(f"  {k:42s} {v['first']:9.3f} {pct(v['first'], w1):6.1f} {v['later_median']:9.3f} {pct(v['later_median'], wl):6.1f}")
    run = timings.get("run") or {}
    if run:
        lines.append("run: " + ", ".join(f"{k} {v:.3f}" for k, v in run.items()))
    if timings.get("run_detail"):
        lines.append("run detail: " + ", ".join(f"{k} {v:.3f}" for k, v in timings["run_detail"].items()))
    return "\n".join(lines)
