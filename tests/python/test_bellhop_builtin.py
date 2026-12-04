"""Fortran Bellhop built with the suite, so it cannot be missing (sonar-vuey; the owner, 2026-12-04: "why cant we just
include all the bellhop stuff in the build for this so it cant not be there?").

The CMake build (option SONAR_BUILD_BELLHOP, default ON; cmake/BellhopProgram.cmake) fetches the Acoustics Toolbox
(GPL-3) at the revision tools/build_oracles.sh pins, builds bellhop.exe and bellhop3d.exe as separate programs (never
linked) into <build>/bin and copies them to python/gpusonar/_bin (git-ignored). The package then finds them with no
environment variable: the variables first (unchanged), then that built-in place, then PATH. Without gfortran, or
offline, configure and build carry on with one loud message (run once here by hand; not in this file).

What is held here, without building anything: (a) the search order, with fake executables in temporary directories;
(b) the CMake option, its wiring to the script and the one pin; (c) .gitignore covers the built programs; (d) the
script's new switches.
"""
from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import warnings
from pathlib import Path

import pytest

from gpusonar.sim import bellhop, bellhop3d

ROOT = Path(__file__).resolve().parents[2]


def _fake(directory: Path, name: str) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text("#!/bin/sh\nexit 1\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


@pytest.fixture
def dirs(monkeypatch, tmp_path):
    """(PATH directory, built-in directory, another directory): all empty; no Bellhop variables."""
    path_dir, builtin, other = tmp_path / "path", tmp_path / "builtin", tmp_path / "other"
    for d in (path_dir, builtin, other):
        d.mkdir()
    monkeypatch.setenv("PATH", str(path_dir))
    for var in ("GPUSONAR_BELLHOP", "GPUSONAR_BELLHOP3D", "GPUSONAR_BELLHOP_NO_FALLBACK", "GPUSONAR_BHC_ARGS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(bellhop, "BUILTIN_DIR", str(builtin))
    bellhop._FALLBACK_WARNED.clear()
    yield path_dir, builtin, other
    bellhop._FALLBACK_WARNED.clear()


def _call(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn()
    return out, [w for w in caught if "ellhop" in str(w.message)]


# --- (a) the search order ---------------------------------------------------------------------------------------------

def test_builtin_dir_is_beside_the_package():
    """Beside the package as imported, symlinks not resolved: the Nix default package is the core package joined by
    symlinks with the separate Bellhop programs in its own `gpusonar/_bin` (flake.nix, sonar-8dq8), so the place must
    follow the path the package was imported from, not the file the symlink points to."""
    import gpusonar
    assert Path(bellhop.BUILTIN_DIR) == Path(os.path.abspath(os.path.dirname(gpusonar.__file__))) / "_bin"


def test_variable_first_then_builtin_then_path(dirs, monkeypatch):
    path_dir, builtin, other = dirs
    on_path = _fake(path_dir, "bellhop.exe")
    out, warned = _call(bellhop.find_bellhop)
    assert out == on_path and warned == []                   # only PATH: as before
    built = _fake(builtin, "bellhop.exe")
    out, warned = _call(bellhop.find_bellhop)
    assert out == built and warned == []                     # the built-in before PATH, silently
    named = _fake(other, "bellhop.exe")
    monkeypatch.setenv("GPUSONAR_BELLHOP", named)
    out, warned = _call(bellhop.find_bellhop)
    assert out == named and warned == []                     # the variable first, unchanged


def test_bellhop3d_variable_then_beside_then_builtin_then_path(dirs, monkeypatch):
    path_dir, builtin, other = dirs
    on_path = _fake(path_dir, "bellhop3d.exe")
    assert bellhop3d.find_bellhop3d() == on_path
    built = _fake(builtin, "bellhop3d.exe")
    out, warned = _call(bellhop3d.find_bellhop3d)
    assert out == built and warned == []
    monkeypatch.setenv("GPUSONAR_BELLHOP", _fake(other, "bellhop.exe"))
    beside = _fake(other, "bellhop3d.exe")
    assert bellhop3d.find_bellhop3d() == beside              # beside GPUSONAR_BELLHOP: a variable's choice, first
    named = _fake(other / "x", "bellhop3d.exe")
    monkeypatch.setenv("GPUSONAR_BELLHOP3D", named)
    assert bellhop3d.find_bellhop3d() == named


def test_builtin_is_preferred_to_a_bellhopcxx_on_path(dirs):
    path_dir, builtin, _ = dirs
    _fake(path_dir, "bellhopcxx")
    built = _fake(builtin, "bellhop.exe")
    out, warned = _call(bellhop.find_bellhop)
    assert out == built and warned == []


def test_builtin_for_a_missing_configured_program_warns_and_no_fallback_refuses(dirs, monkeypatch):
    _, builtin, other = dirs
    built = _fake(builtin, "bellhop.exe")
    built3 = _fake(builtin, "bellhop3d.exe")
    monkeypatch.setenv("GPUSONAR_BELLHOP", str(other / "missing" / "bellhop.exe"))
    monkeypatch.setenv("GPUSONAR_BELLHOP3D", str(other / "missing" / "bellhop3d.exe"))
    out, warned = _call(bellhop.find_bellhop)
    assert out == built and len(warned) == 1 and "built-in" in str(warned[0].message)
    out, warned = _call(bellhop3d.find_bellhop3d)
    assert out == built3 and len(warned) == 1 and "built-in" in str(warned[0].message)
    monkeypatch.setenv("GPUSONAR_BELLHOP_NO_FALLBACK", "1")
    assert bellhop.find_bellhop() is None and bellhop3d.find_bellhop3d() is None


def test_a_builtin_that_is_not_executable_is_not_taken(dirs):
    _, builtin, _ = dirs
    (builtin / "bellhop.exe").write_text("not a program")
    assert bellhop.find_bellhop() is None


def test_tests_that_need_bellhop_ask_the_search_not_the_variable():
    """With a built-in Bellhop, the tests that need it run instead of skipping: none decides from GPUSONAR_BELLHOP
    alone (the comparison tests of test_bellhop_programs_equal.py excepted: they need a Fortran reference named
    there, and are not oracle tests of the suite)."""
    offenders = []
    for path in sorted((ROOT / "tests" / "python").glob("test_*.py")):
        if path.name in ("test_bellhop_programs_equal.py", "test_bellhop_builtin.py"):
            continue
        text = path.read_text()
        if re.search(r"""environ\.get\(\s*["']GPUSONAR_BELLHOP["']""", text):
            offenders.append(path.name)
    assert offenders == []


# --- (b) the CMake option and the one pin ------------------------------------------------------------------------------

PIN = re.compile(r"^commit=([0-9a-f]{40})$", re.M)


def _pin() -> str:
    found = PIN.findall((ROOT / "tools" / "build_oracles.sh").read_text())
    assert len(found) == 1
    return found[0]


def test_cmake_option_is_on_by_default_and_runs_the_script():
    top = (ROOT / "CMakeLists.txt").read_text()
    assert "include(BellhopProgram)" in top
    mod = (ROOT / "cmake" / "BellhopProgram.cmake").read_text()
    assert re.search(r'option\(SONAR_BUILD_BELLHOP "[^"]*" ON\)', mod)
    assert re.search(r'set\(SONAR_BELLHOP_SOURCE_DIR "" CACHE PATH', mod)
    assert "add_custom_target(bellhop ALL" in mod
    script = (ROOT / "cmake" / "build_bellhop.cmake").read_text()
    assert "--bellhop-only" in script and "--source=" in script
    assert "tools/build_oracles.sh" in mod
    # Never linked: no library or link line names Bellhop anywhere in the CMake files.
    for f in [ROOT / "CMakeLists.txt", *sorted((ROOT / "cmake").glob("*.cmake")), *sorted((ROOT / "libs").rglob("CMakeLists.txt")),
              *sorted((ROOT / "python").rglob("CMakeLists.txt")), *sorted((ROOT / "tests").rglob("CMakeLists.txt"))]:
        for line in f.read_text().splitlines():
            if re.search(r"target_link_libraries|add_library|add_executable|IMPORTED", line):
                assert "bellhop" not in line.lower(), f"{f}: {line}"


def test_one_pin_of_the_acoustics_toolbox_in_the_build():
    """The CMake path takes the revision from tools/build_oracles.sh: no CMake file or other build script repeats it.
    (The Nix package nix/acoustics-toolbox.nix keeps its own copy, older than this package; test_nix_flake.py holds it
    equal to this one.)"""
    pin = _pin()
    files = [ROOT / "CMakeLists.txt", *sorted((ROOT / "cmake").glob("*")), *sorted((ROOT / "tools").glob("*.sh")),
             *sorted((ROOT / "tools").glob("*.py"))]
    holders = sorted(str(f.relative_to(ROOT)) for f in files if f.is_file() and pin[:7] in f.read_text())
    assert holders == ["tools/build_oracles.sh"]
    assert pin in (ROOT / "nix" / "acoustics-toolbox.nix").read_text()


# --- (c) the built programs are never committed ------------------------------------------------------------------------

@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="not a git checkout")
def test_gitignore_covers_the_builtin_programs():
    for name in ("bellhop.exe", "bellhop3d.exe", "NOTICE.txt"):
        rel = f"python/gpusonar/_bin/{name}"
        proc = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", "--no-index", rel])
        assert proc.returncode == 0, f"{rel} is not git-ignored"


# --- (d) the script's switches ------------------------------------------------------------------------------------------

def test_script_documents_bellhop_only_and_source():
    out = subprocess.run(["bash", str(ROOT / "tools" / "build_oracles.sh"), "--help"], capture_output=True, text=True,
                         check=True).stdout
    assert "--bellhop-only" in out and "--source=<dir>" in out


def test_script_refuses_bellhop_only_with_bhc(tmp_path):
    proc = subprocess.run(["bash", str(ROOT / "tools" / "build_oracles.sh"), "--bellhop-only", "--bhc", str(tmp_path / "o")],
                          capture_output=True, text=True)
    assert proc.returncode == 2 and "do not go together" in proc.stderr
    assert not (tmp_path / "o").exists()


@pytest.mark.skipif(shutil.which("gfortran") is None or shutil.which("make") is None or shutil.which("git") is None,
                    reason="needs gfortran, make and git (the script checks them first)")
def test_script_refuses_a_git_source_without_the_pinned_commit(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    subprocess.run(["git", "init", "-q", str(src)], check=True)
    proc = subprocess.run(["bash", str(ROOT / "tools" / "build_oracles.sh"), "--bellhop-only", f"--source={src}",
                           str(tmp_path / "o")], capture_output=True, text=True)
    assert proc.returncode == 1 and "without the pinned commit" in proc.stderr and _pin() in proc.stderr
