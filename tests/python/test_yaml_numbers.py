"""Every YAML file in the repository writes its numbers so that PyYAML's plain loader reads them as numbers (sonar-iwq),
and every YAML reader in `python/gpusonar/` uses `gpusonar.config._Loader` so user-written files with unsigned or
dotless exponents (`38.0e3`, `1e3`, `1e-4`) load as `float`, never `str` (sonar-1yq).
"""

import ast
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[2]

# A string a person means as a number: a decimal with an exponent (signed or not), or a spelled-out infinity or
# NaN. YAML 1.1's own forms (`1.0e+3`, `.inf`, `.nan`) never come out as strings, so whatever matches here is
# one PyYAML did not read as a number.
NUMBERISH = re.compile(r"^[-+]?(?:\d[\d_]*\.?\d*|\.\d+)[eE][-+]?\d+$|^[-+]?(?:inf|infinity|nan)$", re.IGNORECASE)


def yaml_files() -> list[Path]:
    """The YAML files git tracks (configs, docs/examples, test fixtures, ...), or every one under the root without git."""
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "*.yaml", "*.yml"], capture_output=True, text=True, check=True).stdout
        files = [ROOT / f for f in out.split()]
    except (OSError, subprocess.CalledProcessError):
        files = [p for p in ROOT.rglob("*.y*ml") if not any(part.startswith(".") or part == "build" for part in p.relative_to(ROOT).parts)]
    return sorted(p for p in files if p.suffix in (".yaml", ".yml") and p.exists())


def numberish_strings(value, where=""):
    """(path, text) of every string value or key under `value` that NUMBERISH matches."""
    if isinstance(value, dict):
        for k, v in value.items():
            if isinstance(k, str) and NUMBERISH.match(k.strip()):
                yield f"{where}.{k} (key)", k
            yield from numberish_strings(v, f"{where}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from numberish_strings(v, f"{where}[{i}]")
    elif isinstance(value, str) and NUMBERISH.match(value.strip()):
        yield where, value


def test_the_pattern_catches_what_pyyaml_reads_as_a_string():
    for text in ("38.0e3", "1e3", "2.5E6", "-1.5e3", "1e-05", "inf", "NaN"):
        assert isinstance(yaml.safe_load(f"v: {text}")["v"], str) and NUMBERISH.match(text), text
    for text in ("38.0e+3", "1.0e-05", "-1.5e-3", "38000.0", ".inf", "-.inf", ".nan", "12"):
        assert not isinstance(yaml.safe_load(f"v: {text}")["v"], str), text
    for text in ("e3", "1.2.3", "v1e3", "kHz", "0x1e3"):
        assert not NUMBERISH.match(text), text


def test_the_repository_has_yaml_files():
    files = [p.relative_to(ROOT).as_posix() for p in yaml_files()]
    assert len(files) > 100 and "configs/deploy/popoto_elevation_rehearsal.yaml" in files and "configs/sediments.yaml" in files


@pytest.mark.parametrize("path", yaml_files(), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_no_number_is_read_as_a_string(path):
    found = [f"{where}: {text!r}" for doc in yaml.safe_load_all(path.read_text(encoding="utf-8")) for where, text in numberish_strings(doc)]
    assert not found, f"{path.relative_to(ROOT)}: PyYAML reads these as strings (write e.g. 38.0e+3 or 38000.0): {found}"


def test_no_module_in_gpusonar_calls_plain_yaml_safe_load():
    """sonar-1yq: every YAML reader under python/gpusonar/ uses config._Loader, never raw yaml.safe_load."""
    pkg = ROOT / "python" / "gpusonar"
    offenders = []
    for py in sorted(pkg.rglob("*.py")):
        if py.name == "config.py":
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                if name in ("safe_load", "safe_load_all"):
                    offenders.append(f"{py.relative_to(ROOT)}:{node.lineno}:{name}")
    assert not offenders, f"raw yaml.safe_load found in python/gpusonar/: {offenders}"


def test_user_facing_yaml_readers_parse_exponents_as_floats(tmp_path):
    """sonar-1yq: user-written sidecars, sediment tables, nav mappings and noise recordings with `38.0e3`, `1.5e3` or
    `1e-4` load as floats across all five readers instead of failing on PyYAML's YAML 1.1 string rule."""
    from gpusonar.navadapter import Mapping
    from gpusonar.sim import bottom, noise_fit
    from gpusonar.sources.wav import WavSource
    from gpusonar.sources.wav_watch import WavWatchSource

    # 1. bottom.sediment_table and bottom.sediment
    sed_path = tmp_path / "sediments.yaml"
    sed_path.write_text(
        "custom_sand:\n"
        "  status: confirmed\n"
        "  reflection: {density: 1.9e3, sound_speed: 1.65e3, delta: 1.5e-2, water_density: 1e3, water_sound_speed: 1.5e3}\n"
        "  w2: 1e-4\n"
        "  gamma2: 3.25\n"
        "  sigma2: 2e-3\n",
        encoding="utf-8",
    )
    tbl = bottom.sediment_table(sed_path)
    assert isinstance(tbl["custom_sand"]["reflection"]["sound_speed"], float)
    assert tbl["custom_sand"]["reflection"]["sound_speed"] == pytest.approx(1650.0)
    assert isinstance(tbl["custom_sand"]["w2"], float) and tbl["custom_sand"]["w2"] == pytest.approx(1e-4)
    params = bottom.sediment("custom_sand", sed_path)
    assert params["nu"] == pytest.approx(1650.0 / 1500.0) and params["rho"] == pytest.approx(1.9)

    # 2. navadapter.Mapping.load
    nav_path = tmp_path / "nav.yaml"
    nav_path.write_text(
        "format: csv\n"
        "time: {field: t, unit: 1e-3, offset_s: 1e-3}\n"
        "sound_speed: {field: c}\n"
        "sigma: {sound_speed: {field: sc, unit: 2e-1}}\n"
        "output: {rate_hz: 1e1}\n",
        encoding="utf-8",
    )
    mapping = Mapping.load(nav_path)
    assert isinstance(mapping.cfg["output"]["rate_hz"], float) and mapping.cfg["output"]["rate_hz"] == 10.0
    assert isinstance(mapping.cfg["sigma"]["sound_speed"]["unit"], float)
    dg = mapping.convert({"t": "10000.0", "c": "1500.0", "sc": "1.5"})
    assert dg is not None and dg["sound_speed"] == pytest.approx(1500.0)
    assert dg["sound_speed_sigma"] == pytest.approx(0.3)

    # 3 & 4 & 5. sources.wav.WavSource, sources.wav_watch.WavWatchSource, and sim.noise_fit.load_recording
    watch_dir = tmp_path / "watch"
    watch_dir.mkdir()
    rate = 96000
    audio = np.zeros((rate // 4, 2), dtype=np.int16)
    audio[:, 0] = 1000
    wavfile.write(watch_dir / "rec.wav", rate, audio)
    sidecar = watch_dir / "rec.yaml"
    sidecar.write_text(
        "array_id: user_pair\n"
        "mode: flank\n"
        "file: rec.wav\n"
        "sample_rate: 9.6e4\n"
        "scale: 1e-1\n"
        "elements: [[0.0, -1.25e-2, 0.0], [0.0, 1.25e-2, 0.0]]\n"
        "pose: {position: [1e1, 2e1, 5.0e0]}\n"
        "transmit:\n"
        "  waveform: {type: lfm, f_start: 20.0e3, f_stop: 38.0e3, duration: 5e-3}\n"
        "  lever_arm: [0.0, 0.0, 5e-1]\n"
        "pings: {times: [1e-2], window: [0.0, 1e-1]}\n"
        "recording_start_ns: 1700000000000000000\n"
        "environment: {sound_speed: 1.5e3}\n",
        encoding="utf-8",
    )
    with WavSource(str(sidecar)) as src:
        rec = src.read(0)
        assert rec.transmit.waveform.f_stop == pytest.approx(38000.0)
        assert rec.geometry.rx_pose.position == pytest.approx((10.0, 20.0, 5.0))
        assert rec.environment.sound_speed == pytest.approx(1500.0)

    watcher = WavWatchSource(str(watch_dir), poll=0.01, settle=0.0, timeout=0.1, max_files=1)
    watched = list(watcher)
    assert len(watched) == 1 and watcher.failed == {}
    assert watched[0].transmit.waveform.f_stop == pytest.approx(38000.0)

    recording = noise_fit.load_recording(str(sidecar))
    assert recording.sample_rate == pytest.approx(96000.0)
    assert recording.positions is not None and recording.positions[1, 1] == pytest.approx(0.0125)
    assert recording.segments[0][0, 0] == pytest.approx(100.0)
