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
import sys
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
    for var in ("GPUSONAR_BELLHOP", "GPUSONAR_BELLHOP3D", "GPUSONAR_BELLHOP_NO_FALLBACK", "GPUSONAR_BHC_ARGS"):
        monkeypatch.delenv(var, raising=False)
    # The built-in Bellhop (python/gpusonar/_bin, put there by the CMake build, sonar-vuey) is pointed at an empty
    # directory, so that these tests see only the programs they make, whether or not this checkout was built with it.
    monkeypatch.setattr(bellhop, "BUILTIN_DIR", str(tmp_path / "builtin"), raising=False)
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


# --- bellhopcuda (sonar-249n): the CUDA build of the same GPL-3 repository, under exactly the bellhopcxx rules ------
# Named in GPUSONAR_BELLHOP / GPUSONAR_BELLHOP3D it runs silently; found on PATH it is a fallback that comes AFTER
# bellhopcxx (nothing new is preferred silently), warns once, is recorded as `program`, and is refused under
# GPUSONAR_BELLHOP_NO_FALLBACK=1. A failure names the program and is never replaced by another program.

def _script(directory, name, body):
    """An executable Python script `name` that logs its arguments to <directory>/<name>.log, then runs `body`."""
    path = directory / name
    log = directory / f"{name}.log"
    path.write_text(f"#!{sys.executable}\nimport pathlib, sys\n"
                    f"pathlib.Path({str(log)!r}).open('a').write(' '.join(sys.argv[1:]) + '\\n')\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path), log


ARR_2D = ("\"'2D'\\n1000.0\\n1 10.0\\n1 20.0\\n1 100.0\\n1\\n1\\n0.0099 0.0 0.067 0.0 5.7 5.7 0 0\\n\"")


def test_program_kind_names_the_family_and_dimension():
    kind = bellhop.bhc_program
    assert kind("/x/bellhopcxx") == ("cxx", "") and kind("/x/bellhopcxx2d") == ("cxx", "2d")
    assert kind("/x/bellhopcuda") == ("cuda", "") and kind("bellhopcuda3d") == ("cuda", "3d")
    assert kind("/x/bellhopcudanx2d") == ("cuda", "nx2d") and kind("BellhopCUDA.exe") == ("cuda", "")
    assert kind("/x/bellhop.exe") is None and kind("/x/bellhop3d.exe") is None and kind("/x/bellhopcudax") is None
    assert bellhop.is_bellhopcuda("/x/bellhopcuda2d") and not bellhop.is_bellhopcuda("/x/bellhopcxx2d")


def test_named_bellhopcuda_is_used_silently_even_under_no_fallback(clean, monkeypatch):
    cuda = _fake_exe(clean, "bellhopcuda")
    _fake_exe(clean, "bellhop.exe")
    monkeypatch.setenv("GPUSONAR_BELLHOP", cuda)
    monkeypatch.setenv("GPUSONAR_BELLHOP_NO_FALLBACK", "1")
    out, warned = _call(bellhop.find_bellhop)
    assert out == cuda and warned == []
    out, warned = _call(bellhop3d.find_bellhop3d)            # one program for 2-D and 3-D, named by the user
    assert out == cuda and warned == []


def test_named_bellhopcuda3d_for_3d_is_used_silently(clean, monkeypatch):
    cuda3 = _fake_exe(clean, "bellhopcuda3d")
    monkeypatch.setenv("GPUSONAR_BELLHOP3D", cuda3)
    out, warned = _call(bellhop3d.find_bellhop3d)
    assert out == cuda3 and warned == []


@pytest.mark.parametrize("family", ["cxx", "cuda"])
def test_a_2d_only_program_named_for_bellhop_gives_its_3d_sibling_for_3d(clean, monkeypatch, tmp_path, family):
    """GPUSONAR_BELLHOP=bellhop<family>2d cannot run 3-D (it refuses -3): the 3-D program beside it is taken, silently,
    as bellhop3d.exe beside a Fortran bellhop.exe is; without one the 3-D search goes on and never returns the 2-D one."""
    here = tmp_path / "bhc"
    here.mkdir()
    two = _fake_exe(here, f"bellhop{family}2d")
    monkeypatch.setenv("GPUSONAR_BELLHOP", two)
    assert bellhop3d.find_bellhop3d() is None
    three = _fake_exe(here, f"bellhop{family}3d")
    out, warned = _call(bellhop3d.find_bellhop3d)
    assert out == three and warned == []


def test_fallback_order_fortran_then_bellhopcxx_then_bellhopcuda(clean):
    cuda = _fake_exe(clean, "bellhopcuda")
    out, warned = _call(bellhop.find_bellhop)                 # only bellhopcuda on PATH: taken, with one warning
    assert out == cuda and len(warned) == 1
    assert cuda in str(warned[0].message) and "bellhopcuda" in str(warned[0].message) and "GPU" in str(warned[0].message)
    out, warned = _call(bellhop.find_bellhop)
    assert out == cuda and warned == []                       # once only
    cxx = _fake_exe(clean, "bellhopcxx")
    out, _ = _call(bellhop.find_bellhop)
    assert out == cxx                                         # bellhopcxx before bellhopcuda
    native = _fake_exe(clean, "bellhop.exe")
    out, warned = _call(bellhop.find_bellhop)
    assert out == native and warned == []                     # Fortran first, silently: nothing changes


def test_bellhop3d_fallback_order_and_warning(clean):
    cuda = _fake_exe(clean, "bellhopcuda")
    out, warned = _call(bellhop3d.find_bellhop3d)
    assert out == cuda and len(warned) == 1 and cuda in str(warned[0].message)
    cxx = _fake_exe(clean, "bellhopcxx")
    assert bellhop3d.find_bellhop3d() == cxx
    native = _fake_exe(clean, "bellhop3d.exe")
    out, warned = _call(bellhop3d.find_bellhop3d)
    assert out == native and warned == []


def test_no_fallback_forbids_bellhopcuda_on_path(clean, monkeypatch):
    _fake_exe(clean, "bellhopcuda")
    monkeypatch.setenv("GPUSONAR_BELLHOP_NO_FALLBACK", "1")
    assert bellhop.find_bellhop() is None
    assert bellhop3d.find_bellhop3d() is None


def test_missing_configured_program_falls_back_to_bellhopcuda_with_a_warning(clean, monkeypatch):
    cuda = _fake_exe(clean, "bellhopcuda")
    monkeypatch.setenv("GPUSONAR_BELLHOP", str(clean / "nowhere" / "bellhop.exe"))
    out, warned = _call(bellhop.find_bellhop)
    assert out == cuda and len(warned) == 1 and "GPUSONAR_BELLHOP" in str(warned[0].message)
    monkeypatch.setenv("GPUSONAR_BELLHOP_NO_FALLBACK", "1")
    assert bellhop.find_bellhop() is None


def test_bellhopcuda_2d_retries_with_the_2d_flag_and_3d_takes_the_3d_flag(clean, monkeypatch, tmp_path):
    body = ("if sys.argv[1:2] == ['-2']:\n"
            f"    pathlib.Path(sys.argv[2] + '.arr').write_text({ARR_2D})\n"
            "    sys.exit(0)\n"
            "if sys.argv[1:2] == ['-3']:\n"
            "    pathlib.Path(sys.argv[2] + '.arr').write_text('ok')\n"
            "    sys.exit(0)\n"
            "sys.exit(2)\n")
    cuda, log = _script(clean, "bellhopcuda", body)
    monkeypatch.setenv("GPUSONAR_BELLHOP", cuda)
    arr = bellhop.run_bellhop(bellhop.OceanEnvironment(depth=50.0, sediment="medium_sand"), 1000.0, 10.0, [20.0], [100.0])
    assert abs(arr.amplitude[0][0][0] - 0.0099) < 1e-9
    run3d = tmp_path / "run3d"
    run3d.mkdir()
    bellhop3d._run(cuda, str(run3d), 10.0)
    assert log.read_text().splitlines() == ["run", "-2 run", "-3 run"]


def test_a_failing_bellhopcuda_is_a_clear_error_naming_it_and_nothing_else_runs(clean, monkeypatch):
    """No usable GPU (or any other failure): BellhopError names the program, carries its own message and says that a
    GPU is needed; the Fortran program on PATH is not run in its place."""
    cuda, _ = _script(clean, "bellhopcuda", "print('CUDA error: no CUDA-capable device is detected')\nsys.exit(1)\n")
    native, native_log = _script(clean, "bellhop.exe", f"pathlib.Path(sys.argv[1] + '.arr').write_text({ARR_2D})\n")
    monkeypatch.setenv("GPUSONAR_BELLHOP", cuda)
    with pytest.raises(bellhop.BellhopError) as err:
        bellhop.run_bellhop(bellhop.OceanEnvironment(depth=50.0, sediment="medium_sand"), 1000.0, 10.0, [20.0], [100.0])
    msg = str(err.value)
    assert "bellhopcuda" in msg and "no CUDA-capable device" in msg and "GPU" in msg
    assert not native_log.exists()
    with pytest.raises(bellhop3d.Bellhop3DError) as err3:
        bellhop3d._run(cuda, str(clean), 10.0)
    assert "bellhopcuda" in str(err3.value) and "GPU" in str(err3.value)


def test_bellhop_provider_records_bellhopcuda(clean, monkeypatch):
    cuda = _fake_exe(clean, "bellhopcuda")
    seen = {}

    def fake_run(env, frequency, source_depth, depths, ranges, n_beams, angles, executable=None, **kw):
        seen["executable"] = executable
        return "arrivals"

    monkeypatch.setattr(bellhop, "run_bellhop", fake_run)
    p = bellhop.BellhopProvider(bellhop.OceanEnvironment(depth=100.0, sediment="medium_sand"), 1000.0, 1000.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert p.arrivals_for(10.0) == "arrivals"
    assert p.program == cuda and seen["executable"] == cuda


def test_bhc_args_reach_bellhopcxx_and_bellhopcuda_but_never_fortran(clean, monkeypatch, tmp_path):
    """GPUSONAR_BHC_ARGS (opt-in): extra arguments before the dimension flag for bellhopcxx / bellhopcuda only."""
    body = (f"pathlib.Path(sys.argv[-1] + '.arr').write_text({ARR_2D})\n")
    cxx, cxx_log = _script(clean, "bellhopcxx", body)
    native, native_log = _script(clean, "bellhop.exe", body)
    monkeypatch.setenv("GPUSONAR_BHC_ARGS", "-1 -mem=200MB")
    env = bellhop.OceanEnvironment(depth=50.0, sediment="medium_sand")
    bellhop.run_bellhop(env, 1000.0, 10.0, [20.0], [100.0], executable=cxx)
    bellhop.run_bellhop(env, 1000.0, 10.0, [20.0], [100.0], executable=native)
    run3d = tmp_path / "run3d"
    run3d.mkdir()
    bellhop3d._run(cxx, str(run3d), 10.0)
    assert cxx_log.read_text().splitlines() == ["-1 -mem=200MB run", "-1 -mem=200MB -3 run"]
    assert native_log.read_text().splitlines() == ["run"]


def test_one_thread_is_refused_for_bellhopcuda(clean, monkeypatch, tmp_path):
    """bellhopcuda -1 merges arrivals unguarded on the GPU: its output changed run to run (sonar-249n). Refused."""
    cuda, log = _script(clean, "bellhopcuda", f"pathlib.Path(sys.argv[-1] + '.arr').write_text({ARR_2D})\n")
    monkeypatch.setenv("GPUSONAR_BHC_ARGS", "-mem=1GB -1")
    with pytest.raises(bellhop.BellhopError, match="refused"):
        bellhop.run_bellhop(bellhop.OceanEnvironment(depth=50.0, sediment="medium_sand"), 1000.0, 10.0, [20.0], [100.0],
                            executable=cuda)
    with pytest.raises(bellhop3d.Bellhop3DError, match="refused"):
        bellhop3d._run(cuda, str(tmp_path), 10.0)
    assert not log.exists()
    monkeypatch.setenv("GPUSONAR_BHC_ARGS", "-mem=1GB")
    bellhop.run_bellhop(bellhop.OceanEnvironment(depth=50.0, sediment="medium_sand"), 1000.0, 10.0, [20.0], [100.0], executable=cuda)
    assert log.read_text().splitlines() == ["-mem=1GB run"]


# --- bellhopcxx runs single-threaded by default (sonar-vuey; the owner, 2026-12-04: "yes single-threaded bellhopcxx
# fallback") ----------------------------------------------------------------------------------------------------------
# Multi-threaded bellhopcxx does not join the two steps of an arrival pair (AllowMerging = numThreads == 1, its
# src/mode/arr.hpp at d28b217, opened), which moved chain results by up to 5 dB and was not repeatable (D-331); on one
# thread with 1 GB of arrival memory it matched Fortran within 0.03 dB and was byte-repeatable. So whenever the
# simulator runs bellhopcxx (found as a fallback or named), it passes `-1 -mem=1GB`, 2-D and 3-D. GPUSONAR_BHC_ARGS, when
# set (even to the empty string), replaces that default entirely. bellhopcuda gets no default (-1 races there) and
# Fortran never gets these arguments.

_WRITE_ARR = f"pathlib.Path(sys.argv[-1] + '.arr').write_text({ARR_2D})\n"


def _runs(exe, tmp_path):
    """One 2-D run through run_bellhop and one 3-D invocation through bellhop3d._run of program `exe`."""
    bellhop.run_bellhop(bellhop.OceanEnvironment(depth=50.0, sediment="medium_sand"), 1000.0, 10.0, [20.0], [100.0],
                        executable=exe)
    run3d = tmp_path / f"run3d_{os.path.basename(exe)}_{len(list(tmp_path.iterdir()))}"
    run3d.mkdir()
    bellhop3d._run(exe, str(run3d), 10.0)


def test_bellhopcxx_default_arguments_are_one_thread_and_1GB():
    assert bellhop.BHC_DEFAULT_ARGS == ("-1", "-mem=1GB")
    assert bellhop.program_args("/x/bellhopcxx") == ["-1", "-mem=1GB"]
    assert bellhop.program_args("/x/bellhopcxx2d") == ["-1", "-mem=1GB"]
    assert bellhop.program_args("/x/bellhopcxx3d") == ["-1", "-mem=1GB"]
    assert bellhop.program_args("/x/bellhopcuda") == []
    assert bellhop.program_args("/x/bellhop.exe") == [] and bellhop.program_args("/x/bellhop3d.exe") == []


def test_bellhopcxx_fallback_runs_single_threaded_by_default(clean, tmp_path):
    cxx, log = _script(clean, "bellhopcxx", _WRITE_ARR)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert bellhop.find_bellhop() == cxx                  # a fallback: nothing else on PATH
    assert any("-1 -mem=1GB" in str(w.message) for w in caught)   # the warning says how it runs
    _runs(cxx, tmp_path)
    assert log.read_text().splitlines() == ["-1 -mem=1GB run", "-1 -mem=1GB -3 run"]


def test_named_bellhopcxx_runs_single_threaded_by_default(clean, monkeypatch, tmp_path):
    cxx, log = _script(clean, "bellhopcxx", _WRITE_ARR)
    monkeypatch.setenv("GPUSONAR_BELLHOP", cxx)
    out, warned = _call(bellhop.find_bellhop)
    assert out == cxx and warned == []                        # named: silent, as before
    bellhop.run_bellhop(bellhop.OceanEnvironment(depth=50.0, sediment="medium_sand"), 1000.0, 10.0, [20.0], [100.0])
    assert log.read_text().splitlines() == ["-1 -mem=1GB run"]


def test_bellhopcxx_retry_with_the_2d_flag_keeps_the_default_arguments(clean, tmp_path):
    body = ("if '-2' in sys.argv:\n"
            f"    pathlib.Path(sys.argv[-1] + '.arr').write_text({ARR_2D})\n"
            "    sys.exit(0)\n"
            "sys.exit(2)\n")
    cxx, log = _script(clean, "bellhopcxx2d", body)
    bellhop.run_bellhop(bellhop.OceanEnvironment(depth=50.0, sediment="medium_sand"), 1000.0, 10.0, [20.0], [100.0],
                        executable=cxx)
    assert log.read_text().splitlines() == ["-1 -mem=1GB run", "-1 -mem=1GB -2 run"]


def test_bellhopcuda_gets_no_default_arguments(clean, tmp_path):
    cuda, log = _script(clean, "bellhopcuda", _WRITE_ARR)
    _runs(cuda, tmp_path)
    assert log.read_text().splitlines() == ["run", "-3 run"]


def test_fortran_never_gets_the_bhc_arguments(clean, monkeypatch, tmp_path):
    native, log = _script(clean, "bellhop.exe", _WRITE_ARR)
    native3, log3 = _script(clean, "bellhop3d.exe", _WRITE_ARR)
    for value in (None, "-1 -mem=1GB"):
        if value is None:
            monkeypatch.delenv("GPUSONAR_BHC_ARGS", raising=False)
        else:
            monkeypatch.setenv("GPUSONAR_BHC_ARGS", value)
        bellhop.run_bellhop(bellhop.OceanEnvironment(depth=50.0, sediment="medium_sand"), 1000.0, 10.0, [20.0], [100.0],
                            executable=native)
        run3d = tmp_path / f"f3d_{value is None}"
        run3d.mkdir()
        bellhop3d._run(native3, str(run3d), 10.0)
    assert log.read_text().splitlines() == ["run", "run"] and log3.read_text().splitlines() == ["run", "run"]


@pytest.mark.parametrize("value, expected", [("-mem=2GB", "-mem=2GB"),          # multi-threaded, less memory
                                             ("", ""),                          # set but empty: no arguments at all
                                             ("-1 -mem=200MB", "-1 -mem=200MB")])
def test_bhc_args_replaces_the_default_entirely(clean, monkeypatch, tmp_path, value, expected):
    """GPUSONAR_BHC_ARGS set (even to the empty string) replaces `-1 -mem=1GB`; the empty value runs the program with
    no arguments, as before this package: multi-threaded, its own 4 GiB of arrival memory."""
    cxx, log = _script(clean, "bellhopcxx", _WRITE_ARR)
    monkeypatch.setenv("GPUSONAR_BHC_ARGS", value)
    assert bellhop.program_args(cxx) == expected.split()
    _runs(cxx, tmp_path)
    pre = (expected + " ") if expected else ""
    assert log.read_text().splitlines() == [f"{pre}run", f"{pre}-3 run"]


def test_providers_record_the_arguments_used(clean, monkeypatch, tmp_path):
    cxx, log = _script(clean, "bellhopcxx", _WRITE_ARR)
    monkeypatch.setenv("GPUSONAR_BELLHOP", cxx)
    p = bellhop.BellhopProvider(bellhop.OceanEnvironment(depth=50.0, sediment="medium_sand"), 1000.0, 200.0,
                                range_step=100.0, depth_step=20.0)
    assert p.program_args is None
    p.arrivals_for(10.0)
    assert p.program == cxx and p.program_args == ["-1", "-mem=1GB"]
    monkeypatch.setenv("GPUSONAR_BHC_ARGS", "")
    p2 = bellhop.BellhopProvider(bellhop.OceanEnvironment(depth=50.0, sediment="medium_sand"), 1000.0, 200.0,
                                 range_step=100.0, depth_step=20.0)
    p2.arrivals_for(10.0)
    assert p2.program_args == []
    # Bellhop3D: the provider and each run entry (the fake 3-D program writes nothing readable, so the run fails after
    # the entry naming the program and its arguments is set).
    monkeypatch.delenv("GPUSONAR_BHC_ARGS")
    monkeypatch.setenv("GPUSONAR_BELLHOP3D", cxx)
    p3 = bellhop3d.Bellhop3DProvider(bellhop.OceanEnvironment(depth=100.0, sediment="medium_sand"), 1000.0, 1000.0)
    with pytest.raises(Exception):
        p3._trace((0.0, 0.0, 10.0), np.array([0]), np.array([0]), np.array([0]))
    assert p3.program == cxx and p3.program_args == ["-1", "-mem=1GB"]


def test_bellhopcuda_fallback_warning_says_its_results_differ_and_are_not_repeatable(clean):
    cuda = _fake_exe(clean, "bellhopcuda")
    out, warned = _call(bellhop.find_bellhop)
    assert out == cuda and len(warned) == 1
    msg = str(warned[0].message)
    assert "differ from Fortran" in msg and "not repeatable" in msg and "docs/tasks/BELLHOP_PROGRAMS.md" in msg
    out, warned = _call(bellhop3d.find_bellhop3d)
    assert out == cuda and "not repeatable" in str(warned[0].message)
