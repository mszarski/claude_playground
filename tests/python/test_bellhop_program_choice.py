"""Which Bellhop program runs is explicit and visible (sonar-6wai, item 1).

When the configured Bellhop (GPUSONAR_BELLHOP / GPUSONAR_BELLHOP3D) is not found, or none is configured and only
`bellhopcxx` (GPL-3, run as a separate process like Bellhop) is on PATH, the suite still falls back (the owner approved
`bellhopcxx` as an optional program), but now: (a) one warning names the program actually used; (b) the provider
records it (`BellhopProvider.program`, and `program` in each `Bellhop3DProvider.runs` entry); (c)
GPUSONAR_BELLHOP_NO_FALLBACK=1 forbids the fallback. A GPUSONAR_BELLHOP that points at a working program is used as
before, with no warning. No Bellhop is run here: fake executables on a temporary PATH.
"""

from __future__ import annotations

import os
import stat
import warnings

import numpy as np
import pytest

from gpusonar.sim import bellhop, bellhop3d


def _fake_exe(directory, name):
    path = directory / name
    path.write_text("#!/bin/sh\nexit 1\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


@pytest.fixture
def clean(monkeypatch, tmp_path):
    """A PATH holding only an empty directory, no Bellhop variables, the once-only warning memory cleared."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir))
    for var in ("GPUSONAR_BELLHOP", "GPUSONAR_BELLHOP3D", "GPUSONAR_BELLHOP_NO_FALLBACK"):
        monkeypatch.delenv(var, raising=False)
    getattr(bellhop, "_FALLBACK_WARNED", set()).clear()
    yield bin_dir
    getattr(bellhop, "_FALLBACK_WARNED", set()).clear()


def _call(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn()
    return out, [w for w in caught if "Bellhop" in str(w.message) or "bellhop" in str(w.message)]


# --- unchanged: a configured program that exists ------------------------------------------------------------------

def test_configured_bellhop_is_used_silently(clean, monkeypatch):
    exe = _fake_exe(clean, "bellhop.exe")
    _fake_exe(clean, "bellhopcxx")
    monkeypatch.setenv("GPUSONAR_BELLHOP", exe)
    out, warned = _call(bellhop.find_bellhop)
    assert out == exe and warned == []


def test_configured_bellhop3d_and_beside_are_used_silently(clean, monkeypatch):
    bh = _fake_exe(clean, "bellhop.exe")
    b3 = _fake_exe(clean, "bellhop3d.exe")
    monkeypatch.setenv("GPUSONAR_BELLHOP", bh)
    out, warned = _call(bellhop3d.find_bellhop3d)           # beside GPUSONAR_BELLHOP
    assert out == b3 and warned == []
    monkeypatch.setenv("GPUSONAR_BELLHOP3D", b3)
    out, warned = _call(bellhop3d.find_bellhop3d)
    assert out == b3 and warned == []


def test_bellhop_exe_on_path_unconfigured_is_silent(clean):
    exe = _fake_exe(clean, "bellhop.exe")
    out, warned = _call(bellhop.find_bellhop)
    assert out == exe and warned == []


# --- (a) the fallback warns once, naming the program ----------------------------------------------------------------

def test_fallback_to_bellhopcxx_warns_once_naming_it(clean):
    cxx = _fake_exe(clean, "bellhopcxx")
    out, warned = _call(bellhop.find_bellhop)
    assert out == cxx
    assert len(warned) == 1 and cxx in str(warned[0].message) and "bellhopcxx" in str(warned[0].message)
    out, warned = _call(bellhop.find_bellhop)                # the same choice again: no second warning
    assert out == cxx and warned == []


def test_missing_configured_bellhop_warns_naming_the_substitute(clean, monkeypatch):
    sub = _fake_exe(clean, "bellhop.exe")
    monkeypatch.setenv("GPUSONAR_BELLHOP", str(clean / "nowhere" / "bellhop.exe"))
    out, warned = _call(bellhop.find_bellhop)
    assert out == sub and len(warned) == 1
    assert sub in str(warned[0].message) and "GPUSONAR_BELLHOP" in str(warned[0].message)


def test_bellhop3d_fallback_to_bellhopcxx_warns(clean):
    cxx = _fake_exe(clean, "bellhopcxx")
    out, warned = _call(bellhop3d.find_bellhop3d)
    assert out == cxx and len(warned) == 1 and cxx in str(warned[0].message)


# --- (c) the fallback can be forbidden -------------------------------------------------------------------------------

def test_no_fallback_forbids_bellhopcxx(clean, monkeypatch):
    _fake_exe(clean, "bellhopcxx")
    monkeypatch.setenv("GPUSONAR_BELLHOP_NO_FALLBACK", "1")
    assert bellhop.find_bellhop() is None
    assert bellhop3d.find_bellhop3d() is None
    with pytest.raises(bellhop.BellhopError):
        bellhop.run_bellhop(bellhop.OceanEnvironment(depth=100.0, sediment="medium_sand"), 1000.0, 10.0, [50.0], [500.0])


def test_no_fallback_forbids_a_substitute_for_a_missing_configured_program(clean, monkeypatch):
    _fake_exe(clean, "bellhop.exe")
    _fake_exe(clean, "bellhop3d.exe")
    monkeypatch.setenv("GPUSONAR_BELLHOP", str(clean / "nowhere" / "bellhop.exe"))
    monkeypatch.setenv("GPUSONAR_BELLHOP3D", str(clean / "nowhere" / "bellhop3d.exe"))
    monkeypatch.setenv("GPUSONAR_BELLHOP_NO_FALLBACK", "1")
    assert bellhop.find_bellhop() is None
    assert bellhop3d.find_bellhop3d() is None


def test_no_fallback_keeps_an_explicitly_named_bellhopcxx(clean, monkeypatch):
    cxx = _fake_exe(clean, "bellhopcxx")
    monkeypatch.setenv("GPUSONAR_BELLHOP", cxx)
    monkeypatch.setenv("GPUSONAR_BELLHOP_NO_FALLBACK", "1")
    out, warned = _call(bellhop.find_bellhop)
    assert out == cxx and warned == []


# --- (b) the provider records the program --------------------------------------------------------------------------

def test_bellhop_provider_records_the_program(clean, monkeypatch):
    exe = _fake_exe(clean, "bellhop.exe")
    monkeypatch.setenv("GPUSONAR_BELLHOP", exe)
    seen = {}

    def fake_run(env, frequency, source_depth, depths, ranges, n_beams, angles, executable=None, **kw):
        seen["executable"] = executable
        return "arrivals"

    monkeypatch.setattr(bellhop, "run_bellhop", fake_run)
    p = bellhop.BellhopProvider(bellhop.OceanEnvironment(depth=100.0, sediment="medium_sand"), 1000.0, 1000.0)
    assert p.program is None
    assert p.arrivals_for(10.0) == "arrivals"
    assert p.program == exe and seen["executable"] == exe


def test_bellhop3d_runs_record_the_program(clean, monkeypatch):
    """The fake program fails, so the run raises; the entry naming the program is written before it runs."""
    exe = _fake_exe(clean, "bellhop3d.exe")
    monkeypatch.setenv("GPUSONAR_BELLHOP3D", exe)
    p = bellhop3d.Bellhop3DProvider(bellhop.OceanEnvironment(depth=100.0, sediment="medium_sand"), 1000.0, 1000.0)
    assert p.program is None
    with pytest.raises(bellhop3d.Bellhop3DError):
        p._trace((0.0, 0.0, 10.0), np.array([0]), np.array([0]), np.array([0]))
    assert p.program == exe
