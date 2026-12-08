"""tools/validate_real_sidecar.py on synthetic captures (CAL-1, sonar-4g8b): a 4-channel recording whose channels 1 and 3
are swapped, channel 2 is dead (-40 dB), the transmit blast clips the ADC and the sidecar states 50 m of water where
the surface and bottom bounces sum to 32 m. The validator must name all four faults by code and pass the same capture
once it is put right. No real data: everything is made here."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.io import wavfile

from gpusonar import simcal, trial_ingest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "validate_real_sidecar.py"
FS, C, PITCH, M = 48000.0, 1500.0, 0.25, 4
F0, F1, PULSE = 8000.0, 12000.0, 0.002
SONAR_Z, H_TRUE = 10.0, 32.0
PINGS = {"first": 0.05, "interval": 0.5, "count": 6}
WINDOW = [0.0, 0.1]


def diffuse_noise(n, rng, positions):
    """Spherically isotropic noise: per frequency, a Gaussian vector with covariance sinc(2 f d_ij / c)."""
    f = np.fft.rfftfreq(n, 1.0 / FS)
    d = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
    out = np.zeros((M, len(f)), dtype=complex)
    for k, fk in enumerate(f):
        g = np.sinc(2.0 * fk * d / C)
        w, v = np.linalg.eigh(g)
        L = v * np.sqrt(np.clip(w, 0.0, None))
        out[:, k] = L @ ((rng.standard_normal(M) + 1j * rng.standard_normal(M)) / np.sqrt(2.0))
    x = np.fft.irfft(out, n=n, axis=1)
    return x / np.std(x)


def chirp(n_extra=0, ring_tau=0.0):
    t = np.arange(int(PULSE * FS) + n_extra) / FS
    x = np.sin(2 * np.pi * (F0 * t + 0.5 * (F1 - F0) / PULSE * t ** 2))
    if ring_tau > 0.0:                                     # amplifier/transducer ring-down after the pulse
        after = t > PULSE
        x[after] = np.sin(2 * np.pi * F1 * t[after]) * np.exp(-(t[after] - PULSE) / ring_tau)
    return x


def make_capture(tmp, faulty, *, seed=3):
    rng = np.random.default_rng(seed)
    duration = PINGS["first"] + PINGS["interval"] * PINGS["count"] + 0.05
    n = int(duration * FS)
    positions = np.stack([(np.arange(M) - 1.5) * PITCH, np.zeros(M), np.zeros(M)], axis=1)
    x = 0.003 * diffuse_noise(n, rng, positions)
    pulse = chirp()
    blast = chirp(n_extra=int(0.008 * FS), ring_tau=0.0015)
    t_surf, t_bot = 2 * SONAR_Z / C, 2 * (H_TRUE - SONAR_Z) / C
    times = PINGS["first"] + PINGS["interval"] * np.arange(PINGS["count"])
    win = int(WINDOW[1] * FS)
    for t in times:
        i0 = int(round(t * FS))
        x[:, i0:i0 + len(blast)] += (3.0 if faulty else 0.3) * blast
        tt = np.arange(win) / FS
        level = np.where(tt >= t_bot, 0.1, np.where(tt >= t_surf, 0.03, 0.0))
        for ch in range(M):                                 # reverberation: scatterers switched on by each bounce
            scat = rng.standard_normal(win) * level
            x[ch, i0:i0 + win] += np.convolve(scat, pulse, mode="full")[:win] * 0.3
    if faulty:
        x[[1, 3]] = x[[3, 1]]                               # cables 1 and 3 swapped
        x[2] *= 0.01                                        # channel 2 dead
    x += 1.0e-4 * rng.standard_normal(x.shape)              # each channel's own electronics
    x = np.clip(x, -1.0, 1.0)
    wavfile.write(tmp / "capture.wav", int(FS), x.T.astype(np.float32))
    side = {
        "array_id": "synthetic_line_4", "mode": "flank", "file": "capture.wav", "sample_rate": 48000.0,
        "levels_mode": "relative",
        "elements": {"count": M, "pitch": PITCH, "axis": [1.0, 0.0, 0.0]}, "boresight": [0.0, 1.0, 0.0],
        "transmit": {"lever_arm": [0.0, 0.0, 0.0], "ringdown_s": 0.002,
                     "waveform": {"type": "lfm", "f_start": F0, "f_stop": F1, "duration": PULSE}},
        "pings": {"times": dict(PINGS), "window": list(WINDOW)},
        "blanking_after_s": 0.012,
        "pose": {"position": [0.0, 0.0, SONAR_Z]},
        "environment": {"sound_speed": C, "water_depth": 50.0 if faulty else H_TRUE},
    }
    (tmp / "capture.yaml").write_text(yaml.safe_dump(side), encoding="utf-8")
    return tmp / "capture.wav", tmp / "capture.yaml"


def run_tool(*args, tmp):
    out = tmp / "preflight.json"
    p = subprocess.run([sys.executable, str(TOOL), *map(str, args), "--json", str(out)], cwd=tmp, capture_output=True, text=True,
                       timeout=600, env=dict(os.environ, OMP_NUM_THREADS="1"))
    return p, json.loads(out.read_text())


@pytest.fixture(scope="module")
def faulty(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("faulty")
    wav, side = make_capture(tmp, True)
    return run_tool("--wav", wav, "--sidecar", side, tmp=tmp)


@pytest.fixture(scope="module")
def corrected(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("corrected")
    wav, side = make_capture(tmp, False)
    return run_tool("--wav", wav, "--sidecar", side, tmp=tmp)


def test_all_four_faults_are_caught_by_code(faulty):
    proc, rep = faulty
    print(proc.stdout)
    assert proc.returncode == 1 and not rep["ok"]
    assert set(rep["errors"]) == {"adc_clipping", "dead_channel", "channel_permutation", "water_depth_mismatch"}
    by = {d["code"]: d["message"] for d in rep["diagnostics"]}
    assert "channel 2" in by["dead_channel"]
    coh = rep["measurements"]["coherence"]
    assert coh["excluded_channels"] == [2]
    assert coh["suspected_map"] == {"0": 0, "1": 3, "3": 1}               # exactly the swapped pair
    assert rep["measurements"]["geometry"]["acoustic_water_depth_m"] == pytest.approx(H_TRUE, abs=2.0)
    assert rep["measurements"]["adc"]["clip_fraction_in_windows"] > 0.01


def test_the_corrected_capture_passes_cleanly(corrected):
    proc, rep = corrected
    print(proc.stdout)
    assert proc.returncode == 0 and rep["ok"] and rep["errors"] == [] and rep["warnings"] == []
    coh = rep["measurements"]["coherence"]
    assert not coh["permuted"] and coh["sound_speed_coherence"] == pytest.approx(C, abs=15.0)
    assert rep["measurements"]["geometry"]["acoustic_water_depth_m"] == pytest.approx(H_TRUE, abs=2.0)


def test_the_report_holds_no_paths_or_samples(faulty, corrected):
    for _proc, rep in (faulty, corrected):
        text = json.dumps(rep)
        assert "capture.wav" not in text and "capture.yaml" not in text and os.sep + "tmp" not in text
        assert all(not (isinstance(v, list) and len(v) > 64) for v in rep["measurements"].values())


def test_schema_faults_have_their_own_codes(tmp_path):
    from gpusonar.config import _Loader
    side = yaml.load("""
sample_rate: 44100.0
levels_mode: absolute
scale: 1.0
gain_db: 20.0
sensitivity_db: -170.0
unconfirmed: [sensitivity_db]
boresight: [0.0, 1.1, 0.0]
elements: {count: 3, pitch: 0.25, axis: [1, 0, 0]}
transmit: {waveform: {type: lfm, f_start: 38.0e3, f_stop: 42.0e3, duration: 0.002, source_level_db_rms: 200.0}}
environment: {sound_speed: 1.5e3, water_depth: "40.0e3"}
""", Loader=_Loader)
    sys.path.insert(0, str(ROOT / "tools"))
    import validate_real_sidecar as v
    rep = v.Report()
    v.check_schema(side, rep, n_channels=4, sample_rate=48000.0)
    assert set(rep.codes()) == {"sample_rate_mismatch", "channel_count_mismatch", "boresight_not_unit", "number_as_string",
                                "levels_absolute_unconfirmed"}
    side.pop("levels_mode")
    rep = v.Report()
    v.check_schema(side, rep)
    assert "levels_mode_missing" in rep.codes()


def test_raw_dump_reads_like_the_wav(tmp_path):
    rng = np.random.default_rng(1)
    x = np.clip(0.3 * rng.standard_normal((5, 1000)), -1, 1)
    for dtype, tol in (("int16_le", 2 ** -15), ("int24_le", 2 ** -23), ("int32_le", 2 ** -31), ("float32_le", 1e-7)):
        p = tmp_path / f"d_{dtype}.bin"
        trial_ingest.write_raw_pcm(p, x, dtype=dtype, header_bytes=17)
        y = trial_ingest.read_raw_pcm(p, dtype=dtype, n_channels=5, header_bytes=17)
        assert y.shape == x.shape and np.max(np.abs(y - x)) <= 1.01 * max(tol, 6.0e-8)   # float32 output
    with pytest.raises(trial_ingest.IngestError, match="whole frames"):
        trial_ingest.read_raw_pcm(tmp_path / "d_int24_le.bin", dtype="int24_le", n_channels=7, header_bytes=17)


def test_channel_order_audit_on_a_reversed_line_is_not_a_fault():
    """A uniform line read backwards has the same spacings: the audit keeps the stated order (fewest channels moved)."""
    rng = np.random.default_rng(7)
    pos = np.stack([np.arange(M) * PITCH, np.zeros(M), np.zeros(M)], axis=1)
    x = diffuse_noise(int(2 * FS), rng, pos)
    f, g, _ = simcal.noise_coherence_matrix([x[::-1]], FS, nfft=512, f_band=(200.0, 7000.0))
    audit = simcal.audit_channel_order(f, g, pos, C)
    assert not audit["permuted"] and audit["sound_speed_coherence"] == pytest.approx(C, abs=15.0)


# --- the offline bundle (tools/pack_calibration_bundle.sh) ---------------------------------------------------------

def _git(*args, cwd):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args], cwd=cwd, check=True,
                   capture_output=True)


def test_bundle_packs_a_clean_commit_and_the_pinned_toolbox(tmp_path):
    import tarfile
    at = tmp_path / "at"
    at.mkdir()
    _git("init", "-q", cwd=at)
    (at / "Makefile").write_text("all:\n")
    _git("add", ".", cwd=at)
    _git("commit", "-q", "-m", "toolbox", cwd=at)
    pin = subprocess.run(["git", "rev-parse", "HEAD"], cwd=at, capture_output=True, text=True, check=True).stdout.strip()
    (at / "later.txt").write_text("after the pin\n")          # a later commit is not what gets bundled
    _git("add", ".", cwd=at)
    _git("commit", "-q", "-m", "later", cwd=at)
    repo = tmp_path / "repo"
    (repo / "tools").mkdir(parents=True)
    _git("init", "-q", cwd=repo)
    (repo / "CMakeLists.txt").write_text("project(x)\n")
    (repo / "tools" / "build_oracles.sh").write_text(f"#!/bin/sh\ncommit={pin}\n")
    _git("add", ".", cwd=repo)
    _git("commit", "-q", "-m", "x", cwd=repo)
    (repo / "uncommitted.wav").write_bytes(b"RIFF")           # never packed: not in the commit
    tool = ROOT / "tools" / "pack_calibration_bundle.sh"
    out = tmp_path / "bundle.tar.gz"
    p = subprocess.run(["bash", str(tool), "--repo", str(repo), "--with-acoustics-toolbox", str(at), "--out", str(out)],
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    with tarfile.open(out) as tf:
        names = {n.lstrip("./") for n in tf.getnames()}
        stamp = tf.extractfile("./SONAR_BUNDLE.txt").read().decode()
        boot = tf.extractfile("./BOOTSTRAP.md").read().decode()
        tf.extractall(tmp_path / "unpacked", filter="data")
    assert {"gpusonar/CMakeLists.txt", "gpusonar/tools/build_oracles.sh", "acoustics-toolbox/Makefile", "install_offline.sh",
            "BOOTSTRAP.md", "SONAR_BUNDLE.txt"} <= names
    assert "gpusonar/uncommitted.wav" not in names and "acoustics-toolbox/later.txt" not in names
    assert pin in stamp and str(tmp_path) not in stamp + boot              # no machine paths in what travels
    h = subprocess.run(["bash", str(tmp_path / "unpacked" / "install_offline.sh"), "--help"], capture_output=True, text=True, timeout=30)
    assert h.returncode == 0 and "usage" in h.stdout.lower()
    inside = subprocess.run(["bash", str(tool), "--repo", str(repo), "--out", str(repo / "b.tar.gz")], capture_output=True, text=True,
                            timeout=60)
    assert inside.returncode == 2 and "inside the repository" in inside.stderr and not (repo / "b.tar.gz").exists()


def test_a_yaml_syntax_error_is_named_not_a_traceback(tmp_path):
    """Project audit 2026-12 follow-up (sonar-s9mc): a sidecar with a YAML syntax error ended in a yaml.ScannerError
    traceback (yaml.YAMLError is not a ValueError). It is now the error `sidecar_unreadable`, naming the line and
    column and what the parser found, with no path in the report."""
    (tmp_path / "capture.wav").write_bytes(b"")
    (tmp_path / "capture.yaml").write_text("sample_rate: 96000.0\nelements: [[0, 0, 0]\nfile: capture.wav\n", encoding="utf-8")
    p, rep = run_tool("--wav", tmp_path / "capture.wav", "--sidecar", tmp_path / "capture.yaml", tmp=tmp_path)
    assert p.returncode == 1 and "Traceback" not in p.stderr, p.stderr[-2000:]
    assert rep["errors"] == ["sidecar_unreadable"]
    msg = rep["diagnostics"][0]["message"]
    assert "YAML syntax error" in msg and "line 3" in msg and "column" in msg, msg
    assert str(tmp_path) not in json.dumps(rep) and "capture.yaml" not in json.dumps(rep)
