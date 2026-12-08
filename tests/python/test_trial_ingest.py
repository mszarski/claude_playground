"""tools/ingest_trial_log.py on a synthetic trial (CAL-2, sonar-4g8b): an AUV making 1.5 m/s while yawing at 0.4 deg/s,
recorded as raw 24-bit interleaved PCM (8 elements + a transmit-monitor loopback channel whose pulse has a -2 dB
band-edge droop and phase ripple), a 50 Hz INS/DVL log in a vendor convention (configs/nav/generic_csv.yaml: east-north-up,
compass heading, pitch positive nose down, body velocity in mm/s, milliseconds) and a CTD cast. The records must carry the
sub-ping poses, the measured pulse as their replica (which recovers the matched-filter loss an ideal chirp suffers), the
cast as their sound-speed profile, and give the same tracks in the Python and C++ live chains. No real data."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from gpusonar import _gpusonar as core
from gpusonar import environment_feeds as ef
from gpusonar import trial_ingest as ti
from gpusonar.sim.waveform import SampledWaveform
from gpusonar.sources import make_source

ROOT = Path(__file__).resolve().parents[2]
FS, C = 48000.0, 1500.0
F0, F1, PULSE = 8000.0, 12000.0, 0.005
N_EL, PITCH = 8, 0.0625
SURGE, YAW_RATE, YAW0, DEPTH = 1.5, np.radians(0.4), np.radians(30.0), 15.0
PINGS = {"first": 0.2, "interval": 0.5, "count": 8}
WINDOW = [0.0, 0.2]
START_NS = 2_000_000_000                       # recording_start_ns on the navigation clock (2 s after its t = 0)
NAV_SOUND_SPEED = 1498.2
TARGET = np.array([-60.0, 105.0, DEPTH])       # a fixed object in the world, abeam to starboard
LEAD = 0.001                                   # the pulse leaves 1 ms after the transmit trigger (room for the ripple's precursor)


def truth(t):
    """Vehicle state at nav time t (s): position NED, yaw, velocity NED (constant surge, constant yaw rate)."""
    yaw = YAW0 + YAW_RATE * t
    pos = np.array([SURGE / YAW_RATE * (np.sin(yaw) - np.sin(YAW0)), -SURGE / YAW_RATE * (np.cos(yaw) - np.cos(YAW0)), DEPTH])
    return pos, yaw, SURGE * np.array([np.cos(yaw), np.sin(yaw), 0.0])


def rot(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def ideal_pulse():
    t = np.arange(int(PULSE * FS) + 1) / FS
    return np.sin(2 * np.pi * (F0 * t + 0.5 * (F1 - F0) / PULSE * t ** 2))


def distortion(f):
    """The amplifier and transducer between drive and water (ours, synthetic): -2 dB droop at the band edges and a
    0.78 rad phase ripple across the band."""
    fc, hb = 0.5 * (F0 + F1), 0.5 * (F1 - F0)
    gain = 10 ** (-2.0 * np.clip(((f - fc) / hb) ** 2, 0.0, 1.0) / 20.0)
    return gain * np.exp(1j * 0.78 * np.sin(2 * np.pi * (f - F0) / hb))


def delayed(spectrum, f, n, delay):
    return np.fft.irfft(spectrum * np.exp(-2j * np.pi * f * delay), n=n)


def write_nav_csv(path):
    rows = ["t_ms,east_m,north_m,up_m,depth_m,roll_deg,pitch_deg,heading_deg,fwd_mm_s,stbd_mm_s,down_mm_s,sv_m_s,alt_m,bottom_lock,"
            "roll_sd_deg,depth_sd_m,alt_sd_m"]
    for k in range(int(9.0 * 50)):                                   # 50 Hz for 9 s
        t = k / 50.0
        pos, yaw, _vel = truth(t)
        rows.append(f"{t * 1e3:.3f},{pos[1]:.6f},{pos[0]:.6f},{-pos[2]:.6f},{pos[2]:.6f},0.0,0.0,{np.degrees(yaw):.9f},"
                    f"{SURGE * 1e3:.3f},0.0,0.0,{NAV_SOUND_SPEED},25.0,1,0.02,0.05,0.2")
    path.write_text("\n".join(rows) + "\n")


@pytest.fixture(scope="module")
def trial(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("trial")
    rng = np.random.default_rng(11)
    duration = PINGS["first"] + PINGS["interval"] * PINGS["count"] + 0.3
    n = int(duration * FS)
    audio = 0.01 * rng.standard_normal((N_EL + 1, n))
    levers = np.stack([(np.arange(N_EL) - (N_EL - 1) / 2) * PITCH, np.zeros(N_EL), np.zeros(N_EL)], axis=1)
    nblk = int(WINDOW[1] * FS)
    f = np.fft.rfftfreq(nblk, 1.0 / FS)
    real_pulse = np.fft.rfft(ideal_pulse(), nblk) * distortion(f) * np.exp(-2j * np.pi * f * LEAD)   # what leaves the transducer
    times = PINGS["first"] + PINGS["interval"] * np.arange(PINGS["count"])
    for t in times:
        i0 = int(round(t * FS))
        t_nav = START_NS * 1e-9 + t
        pos_tx, yaw_tx, _ = truth(t_nav)
        tau0 = 2.0 * np.linalg.norm(TARGET - pos_tx) / C
        pos_rx, yaw_rx, _ = truth(t_nav + tau0)
        for e in range(N_EL):
            rx = pos_rx + rot(yaw_rx) @ levers[e]
            tau = (np.linalg.norm(TARGET - pos_tx) + np.linalg.norm(TARGET - rx)) / C
            audio[e, i0:i0 + nblk] += 0.05 * delayed(real_pulse, f, nblk, tau)
        audio[N_EL, i0:i0 + nblk] = 0.5 * delayed(real_pulse, f, nblk, 0.0) + 1e-4 * rng.standard_normal(nblk)
    ti.write_raw_pcm(tmp / "capture.bin", audio, dtype="int24_le", header_bytes=64)
    side = {"array_id": "synthetic_line_8", "mode": "flank", "sample_rate": FS, "levels_mode": "relative",
            "raw": {"dtype": "int24_le", "n_channels": N_EL + 1, "header_bytes": 64},
            "elements": {"count": N_EL, "pitch": PITCH, "axis": [1.0, 0.0, 0.0]}, "boresight": [0.0, 1.0, 0.0],
            "transmit": {"lever_arm": [0.0, 0.0, 0.0], "monitor_channel": N_EL, "ringdown_s": 0.002,
                         "waveform": {"type": "lfm", "f_start": F0, "f_stop": F1, "duration": PULSE, "window_alpha": 0.0}},
            "pings": {"times": dict(PINGS), "window": list(WINDOW)}, "recording_start_ns": START_NS,
            "environment": {"sound_speed": C, "water_depth": 40.0}}
    (tmp / "capture.yaml").write_text(yaml.safe_dump(side))
    write_nav_csv(tmp / "nav.csv")
    z = np.arange(0.0, 41.0, 2.0)
    (tmp / "cast.csv").write_text("depth_m,temperature_c,salinity_psu\n" + "\n".join(
        f"{d},{14.0 - 0.1 * d:.3f},{34.5 + 0.01 * d:.3f}" for d in z) + "\n")
    out = tmp / "records.h5"
    p = subprocess.run([sys.executable, str(ROOT / "tools" / "ingest_trial_log.py"), "--raw-pcm", tmp / "capture.bin",
                        "--sidecar", tmp / "capture.yaml", "--nav", tmp / "nav.csv", "--nav-map",
                        ROOT / "configs" / "nav" / "generic_csv.yaml", "--ctd", tmp / "cast.csv", "--out", out,
                        "--summary", tmp / "ingest.json"], capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, OMP_NUM_THREADS="1"), cwd=tmp)
    assert p.returncode == 0, p.stderr[-3000:]
    src = make_source({"type": "container", "path": str(out)})
    records = [src.read(i) for i in range(len(src))]
    return {"records": records, "summary": json.loads((tmp / "ingest.json").read_text()), "times": times, "tmp": tmp,
            "real_pulse": real_pulse, "f": f, "nblk": nblk}


def test_records_are_valid_and_complete(trial):
    recs, s = trial["records"], trial["summary"]
    assert len(recs) == PINGS["count"] and s["dropped_pings"] == 0 and s["channels"] == N_EL and s["monitor_channel"] == N_EL
    for r in recs:
        assert core.validate(r).ok, str(core.validate(r))
        assert r.samples.n_channels == N_EL                            # the monitor channel is not an element
    assert s["nav"]["rate_hz"] == pytest.approx(50.0, rel=1e-6) and s["ctd"]["anchored"]
    text = json.dumps(s)
    assert str(trial["tmp"]) not in text and "capture" not in text      # counts only


def test_navigation_holds_the_sub_ping_trajectory(trial):
    for r, t in zip(trial["records"], trial["times"]):
        t_tx_nav = START_NS * 1e-9 + t
        ins = r.navigation.ins
        assert 10 <= len(ins) <= 11                                    # 50 Hz across the 0.2 s window
        for a in ins:
            pos, yaw, vel = truth(t_tx_nav + a.t)
            assert 0.0 <= a.t <= WINDOW[1] + 1e-9
            assert np.allclose(a.position, pos, atol=2e-6) and a.rpy[2] == pytest.approx(yaw, abs=1e-9)
            assert np.allclose(a.velocity, vel, atol=1e-6)
            assert a.rates[2] == pytest.approx(YAW_RATE, rel=1e-3) and abs(a.rates[0]) < 1e-9
        dvl = r.navigation.dvl
        assert len(dvl) == len(ins) and all(np.allclose(q.velocity_body, (SURGE, 0, 0), atol=1e-6) and q.altitude == 25.0 for q in dvl)
        assert all(d.depth == pytest.approx(DEPTH) for d in r.navigation.depth)
        pos, yaw, vel = truth(t_tx_nav)                                # the pose at transmit, between two fixes
        tx = r.geometry.tx_pose
        assert np.allclose(tx.position, pos, atol=2e-4) and tx.rpy[2] == pytest.approx(yaw, abs=1e-8)
        assert np.allclose(tx.velocity, vel, atol=1e-4) and tx.rates[2] == pytest.approx(YAW_RATE, rel=1e-3)
        assert r.transmit.time_ns == START_NS + int(round(t * 1e9))


def test_the_cast_is_the_records_profile_anchored_to_the_vehicle(trial):
    r = trial["records"][0]
    z, c = np.asarray(r.environment.profile_depth), np.asarray(r.environment.profile_speed)
    assert np.all(np.diff(z) > 0) and z[0] == 0.0 and z[-1] == 40.0
    assert float(np.interp(DEPTH, z, c)) == pytest.approx(NAV_SOUND_SPEED, abs=1e-6)          # the vehicle's own sensor
    grid = np.arange(0.0, 41.0, 2.0)
    teos = ef.seawater_sound_speed(14.0 - 0.1 * grid, 34.5 + 0.01 * grid, grid, equation="teos10_poly")
    shift = NAV_SOUND_SPEED - float(np.interp(DEPTH, grid, teos))
    assert c[-1] == pytest.approx(teos[-1] + shift * np.exp(-(40.0 - DEPTH) / 75.0), abs=1e-6)


def _peak_snr_db(x, h, i_lo, i_hi):
    """Matched-filter output of `x` with unit-energy filter `h`: peak power over [i_lo, i_hi) against the mean power
    elsewhere."""
    from scipy.signal import correlate, hilbert
    y = np.abs(hilbert(correlate(x, h / np.linalg.norm(h), mode="full")[len(h) - 1:])) ** 2
    noise = np.concatenate([y[:i_lo], y[i_hi:]])
    return 10.0 * np.log10(y[i_lo:i_hi].max() / noise.mean())


def test_the_monitor_replica_recovers_the_matched_filter_loss(trial):
    r = trial["records"][0]
    assert r.transmit.waveform.type == core.WaveformType.Arbitrary
    replica = SampledWaveform.from_record(r.transmit.waveform).passband(FS)
    ideal = ideal_pulse()
    true = np.fft.irfft(trial["real_pulse"], n=trial["nblk"])[: len(replica)]
    gains, best = [], []
    for rec in trial["records"]:
        x = np.asarray(rec.samples.array, dtype=float)
        for e in range(N_EL):
            k = int(np.argmax(np.abs(np.correlate(x[e], true, mode="valid"))))
            lo, hi = max(0, k - 200), k + 200
            gains.append(_peak_snr_db(x[e], replica, lo, hi) - _peak_snr_db(x[e], ideal, lo, hi))
            best.append(_peak_snr_db(x[e], true, lo, hi) - _peak_snr_db(x[e], replica, lo, hi))
    gain = float(np.median(gains))
    print(f"replica over ideal chirp: {gain:+.2f} dB; true pulse over replica: {float(np.median(best)):+.2f} dB")
    assert gain >= 1.2                                     # the designed ripple and droop cost the ideal chirp about 1.4 dB
    assert abs(float(np.median(best))) < 0.1               # the replica is as good as knowing the pulse


def test_python_and_cpp_live_chains_agree_on_the_ingested_records(trial):
    from gpusonar.live import LiveChain
    cfg = {"bearings_deg": [-60.0, 60.0, 2.0], "range_cell_m": 1.0, "cfar": {"pfa": 1e-6, "guard_m": 10.0, "train_m": 30.0},
           "min_snr_db": 12.0, "backend": "host",
           "tracker": {"range_sigma": 3.0, "bearing_sigma_deg": 4.0, "confirm_hits": 3, "max_misses": 2},
           "classify": {"min_speed": 1.0, "static_speed": 0.6, "max_fit_rms": 10.0, "multipath": None}}
    reports = {}
    for engine in ("python", "cpp"):
        with LiveChain(dict(cfg, engine=engine)) as chain:
            reports[engine] = chain.run([r.copy() for r in trial["records"]])
    last_py, last_cpp = reports["python"][-1]["tracks"], reports["cpp"][-1]["tracks"]
    assert last_py, "no track on the fixed object"
    assert [(t["id"], t["kind"]) for t in last_py] == [(t["id"], t["kind"]) for t in last_cpp]
    for a, b in zip(last_py, last_cpp):
        assert np.hypot(a["x"] - b["x"], a["y"] - b["y"]) < 0.5


def test_nav_adapter_summary_and_datagram_file_give_the_same_track(trial):
    """tools/nav_adapter.py: --summary checks a log offline (no positions in it); its --out-file datagrams read back as
    the same track as the vendor log through its mapping."""
    tmp = trial["tmp"]
    mapping = ROOT / "configs" / "nav" / "generic_csv.yaml"
    tool = [sys.executable, str(ROOT / "tools" / "nav_adapter.py"), str(mapping), "--replay", str(tmp / "nav.csv")]
    p = subprocess.run([*tool, "--summary"], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    s = json.loads(p.stdout)
    assert s["fixes"] == 450 and s["rate_hz"] == pytest.approx(50.0) and s["velocity_logged"] and set(s) == {
        "fixes", "span_s", "rate_hz", "max_gap_s", "velocity_logged", "altitude_fixes", "sound_speed_fixes"}
    p = subprocess.run([*tool, "--out-file", str(tmp / "nav.jsonl")], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    a = ti.load_nav_track(tmp / "nav.csv", mapping)
    b = ti.load_nav_track(tmp / "nav.jsonl")
    assert np.array_equal(a.time_ns, b.time_ns) and np.allclose(a.position, b.position) and np.allclose(a.rpy, b.rpy)
    assert np.allclose(a.velocity, b.velocity) and np.allclose(a.altitude, b.altitude, equal_nan=True)


def test_refused_formats_are_named_not_guessed(tmp_path):
    for ext in (".oculus", ".aris", ".raw"):
        f = tmp_path / f"x{ext}"
        f.write_bytes(b"\0" * 64)
        with pytest.raises(ti.IngestError, match="not element data|no format description"):
            ti.read_daq(f)
