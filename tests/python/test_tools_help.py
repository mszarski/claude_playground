"""Every Python tool under tools/ answers `--help` with its help and does nothing else (audit B6, A14).

Each runs in a subprocess from the repository root: it must exit 0, print a usage line, and leave the working tree as
it was (no new, changed or deleted file in `git status`, no file it lists changed in content, no `--help` directory). A
tool that needs something this machine may not have is skipped only for the reason stated in SKIP.
The shell scripts in tools/ (build_*.sh, gpu_job.sh, test.sh) are held to the same: `-h` or `--help` prints their header
and exits 0 before anything runs, and the three that take an output directory refuse one that looks like an option
(`build_oracles.sh --help` used to reach `rm -rf` of it)."""
import hashlib
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOLS = sorted(p.name for p in (ROOT / "tools").glob("*.py"))
SCRIPTS = sorted(p.name for p in (ROOT / "tools").glob("*.sh"))
OUT_DIR_SCRIPTS = ("build_hsb.sh", "build_nvus_reference.sh", "build_oracles.sh", "doppler_gpu_runs.sh", "pack_calibration_bundle.sh")

# tool -> (condition under which it cannot answer --help here, reason)
SKIP = {}


_IGNORE_DIRS = {".git", "build", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".venv"}


def _has_git():
    try:
        subprocess.run(["git", "status"], cwd=ROOT, capture_output=True, check=True)
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


HAS_GIT = _has_git()


def _tree_state():
    if HAS_GIT:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        state = {}
        for line in out.splitlines():
            path = ROOT / line[3:].split(" -> ")[-1]
            state[line] = hashlib.sha1(path.read_bytes()).hexdigest() if path.is_file() else None
        return state
    state = {}
    for cur, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in sorted(dirs) if d not in _IGNORE_DIRS and not d.startswith(".pytest")]
        rel_dir = pathlib.Path(cur).relative_to(ROOT)
        for f in sorted(files):
            if f.endswith((".pyc", ".pyo")):
                continue
            p = pathlib.Path(cur) / f
            try:
                st = p.stat()
                state[str(rel_dir / f)] = (st.st_size, st.st_mtime_ns)
            except OSError:
                state[str(rel_dir / f)] = None
    return state


def test_every_tool_is_listed():
    assert len(TOOLS) >= 50 and "fetch_picmus.py" in TOOLS
    # the remote-box calibration tools (CAL-1..3, sonar-4g8b)
    assert {"validate_real_sidecar.py", "ingest_trial_log.py", "nav_adapter.py", "run_box_calibration.py"} <= set(TOOLS)
    assert "sonar_sim_host.py" in TOOLS                      # the real-time tick host's runner (sonar-eau0)
    assert "woa_site_profile.py" in TOOLS                    # the WOA23 site-profile fetcher (sonar-pavk)
    assert "hull_form_ts.py" in TOOLS                        # hull-form target strength against aspect (sonar-ba7d)


@pytest.mark.parametrize("name", TOOLS)
def test_tool_help_only_prints_help(name):
    if name in SKIP and SKIP[name][0]():
        pytest.skip(SKIP[name][1])
    before = _tree_state()
    env = dict(os.environ, OMP_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run([sys.executable, str(ROOT / "tools" / name), "--help"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, f"{name}: exit {out.returncode}\n{out.stderr[-2000:]}"
    assert "usage:" in out.stdout.lower(), f"{name} printed no usage line:\n{out.stdout[:500]}"
    assert not (ROOT / "--help").exists(), f"{name} made a directory or file named --help"
    assert _tree_state() == before, f"{name} --help changed the working tree"


@pytest.mark.parametrize("flag", ["--help", "-h"])
@pytest.mark.parametrize("name", SCRIPTS)
def test_script_help_only_prints_help(name, flag, tmp_path):
    before = _tree_state()
    out = subprocess.run(["bash", str(ROOT / "tools" / name), flag], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, f"{name}: exit {out.returncode}\n{out.stderr[-2000:]}"
    assert "usage:" in out.stdout.lower(), f"{name} printed no usage line:\n{out.stdout[:500]}"
    assert not any(tmp_path.iterdir()), f"{name} {flag} wrote into its working directory"
    assert _tree_state() == before, f"{name} {flag} changed the working tree"


@pytest.mark.parametrize("name", OUT_DIR_SCRIPTS)
@pytest.mark.parametrize("args", [[], ["-x"], ["--out"]])
def test_scripts_refuse_a_missing_or_option_like_output_directory(name, args, tmp_path):
    out = subprocess.run(["bash", str(ROOT / "tools" / name), *args], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert out.returncode == 2 and "usage:" in out.stderr, f"{name} {args}: exit {out.returncode}\n{out.stderr[-1000:]}"
    assert not any(tmp_path.iterdir())


def test_every_script_is_covered():
    assert set(SCRIPTS) == {"build_hsb.sh", "build_nvus_reference.sh", "build_oracles.sh", "doppler_gpu_runs.sh", "gpu_job.sh",
                            "pack_calibration_bundle.sh", "sim_speed_runs.sh", "test.sh"}
