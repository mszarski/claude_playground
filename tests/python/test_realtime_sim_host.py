"""The real-time tick-driven simulation host (RTSIM-2..4, sonar-eau0): `sim/realtime_host.py`, `sim/own_rays_cache.py`,
`sim/transport.py`, `sim/reverb.py::TiledWorldTexture`, `sources/flank_stream.py::CausalStreamFramer` and
`tools/sonar_sim_host.py`. Everything here is opt-in: the host's pings are `simulate_ping`'s (held equal below), and
nothing existing is changed. Sockets: loopback only."""

from __future__ import annotations

import io
import json
import os
import pathlib
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from scipy.signal import butter, hilbert, sosfiltfilt, welch

from gpusonar import _gpusonar as core
from gpusonar.sim import simulator, transport as tp
from gpusonar.sim.realtime_host import AssetSpec, RealtimeSimHost, TickState, WakeRibbon
from gpusonar.sim.scene import Scene

ROOT = pathlib.Path(__file__).resolve().parents[2]
C = 1500.0
ENV = {"sound_speed": C}
SONAR = {"name": "flank_32", "overrides": {"receive": {"window": {"range": [100.0, 400.0]}}}}
CHAIN = {"bearings_deg": [-40.0, 40.0, 1.0], "range_cell_m": 1.0, "cfar": {"pfa": 1e-6, "guard_m": 15.0, "train_m": 50.0},
         "min_snr_db": 12.0, "backend": "host",
         "tracker": {"range_sigma": 3.0, "bearing_sigma_deg": 1.0, "confirm_hits": 3, "max_misses": 2},
         "classify": {"min_speed": 1.0, "static_speed": 0.6, "max_fit_rms": 10.0, "multipath": None}}
TICK_HZ = 50.0


def own_state(t):
    return {"position_ned": (1.5 * t, 0.0, 0.0), "velocity_ned": (1.5, 0.0, 0.0)}


def truth_a(t):
    return np.array([40.0 - 3.0 * t, 250.0, 0.0]), np.array([-3.0, 0.0, 0.0])


def truth_b(t):
    return np.array([-60.0 + 2.0 * (t - 4.0), 320.0, 0.0]), np.array([2.0, 0.0, 0.0])


# --- specs and states ----------------------------------------------------------------------------------------------

def test_specs_and_states_refuse_what_is_not_carried():
    with pytest.raises(ValueError, match="not carried"):
        AssetSpec("hull", "mesh")
    with pytest.raises(ValueError, match="target_strength_db"):
        AssetSpec("p", "point")
    with pytest.raises(ValueError, match="cast_shadow"):
        AssetSpec("p", "point", target_strength_db=10.0, cast_shadow=True)
    with pytest.raises(ValueError, match="offsets_m"):
        AssetSpec("h", "highlights", target_strength_db=5.0, shape_config={})
    with pytest.raises(ValueError, match="unknown keys"):
        AssetSpec("w", "point", target_strength_db=5.0, wake_config={"bem_m": 3.0})
    with pytest.raises(ValueError, match="radiated_noise"):
        AssetSpec("s", "passive_source")
    s = TickState.from_any({"position_ned": [1, 2, 3], "rpy_deg": [0, 0, 90]}, 4.0)
    assert s.t_s == 4.0 and s.rpy_rad[2] == pytest.approx(np.pi / 2)
    with pytest.raises(ValueError, match="unknown keys"):
        TickState.from_any({"position_ned": [0, 0, 0], "speed": 3}, 0.0)
    with pytest.raises(ValueError, match="deploy_cfg"):
        RealtimeSimHost(SONAR, ENV, {"ping_interval": 2.0}, backend="host")
    host = RealtimeSimHost(SONAR, ENV, backend="host")
    host.on_tick(1.0, own_state(1.0))
    with pytest.raises(ValueError, match="went back"):
        host.on_tick(0.5, own_state(0.5))


# --- the host's ping is simulate_ping's ----------------------------------------------------------------------------

def test_host_ping_is_simulate_ping_with_the_pose_buffers_and_the_static_world_is_never_written():
    static = Scene().add_points([[-30.0, 300.0, 0.0]], target_strength_db=5.0)
    before = (static.positions.copy(), static.amplitudes.copy(), list(static.labels), len(static.modifiers))
    host = RealtimeSimHost(SONAR, ENV, backend="host", static_scene=static, noise_rms=0.0, adc=False)
    host.upsert_asset(AssetSpec("a", "point", target_strength_db=10.0))
    host.upsert_asset(AssetSpec("h", "highlights", shape_config={"offsets_m": [[5.0, 0.0, 0.0], [-5.0, 0.0, 0.0]],
                                                                  "target_strength_db": [3.0, 6.0]}))
    own_buf = core.PoseRingBuffer(45.0)
    a_buf = core.PoseRingBuffer(45.0)
    events = []
    for k in range(int(3.0 * TICK_HZ) + 1):
        t = k / TICK_HZ
        if k == 20:
            host.trigger_ping()
        p, v = truth_a(t)
        own_buf.push_state(t, position=own_state(t)["position_ned"], velocity=own_state(t)["velocity_ned"])
        a_buf.push_state(t, position=tuple(p), velocity=tuple(v))
        yaw = 0.2 * t
        events += host.on_tick(t, own_state(t), {"a": {"position_ned": p, "velocity_ned": v},
                                                 "h": {"position_ned": (10.0, 200.0, 0.0), "rpy_rad": (0.0, 0.0, yaw),
                                                       "rates_rad_s": (0.0, 0.0, 0.2)}})
    pings = [e for e in events if e.kind == "ping"]
    assert len(pings) == 1
    ev = pings[0]
    t_tx = 20 / TICK_HZ
    assert ev.t_tx == pytest.approx(t_tx)
    # Causal: published at the first tick at or after the end of the receive window.
    assert ev.sim_time_s >= ev.t_window_end - 1e-9 and ev.sim_time_s - ev.t_window_end < 1.0 / TICK_HZ + 1e-9
    assert ev.t_window_end == pytest.approx(t_tx + 2.0 * 400.0 / C + 1.0)

    scene, tbufs = host.build_ping_scene(t_tx, ["a", "h"])
    assert len(scene) == 1 + 1 + 2 and sorted(tbufs) == [1, 2, 3]
    ref = simulator.simulate_ping(host.sonar, None, scene, environment=ENV, sequence=0, time_ns=int(round(t_tx * 1e9)),
                                  scenario_time=t_tx, noise_rms=0.0, adc=False,
                                  rng=np.random.default_rng([0, 1, 0]), backend=core.Backend.Host,
                                  exact_ray_doppler=True, ownship_pose_buffer=own_buf, target_pose_buffers=tbufs)
    assert np.array_equal(ev.record.samples.array, ref.samples.array)
    assert len(ev.record.navigation.ins) >= 2
    # The single-point buffer the host keeps holds what we pushed.
    np.testing.assert_allclose(tbufs[1].at(1.234).position, a_buf.at(1.234).position, atol=1e-12)
    # The rigid highlights rotate with the body: offsets R(yaw) r_b.
    yaw = 0.2 * 1.0
    np.testing.assert_allclose(tbufs[2].at(1.0).position,
                               np.array([10.0, 200.0, 0.0]) + 5.0 * np.array([np.cos(yaw), np.sin(yaw), 0.0]), atol=1e-9)
    assert host.static_scene is static and host.static_scene_builds == 1
    assert np.array_equal(static.positions, before[0]) and np.array_equal(static.amplitudes, before[1])
    assert static.labels == before[2] and len(static.modifiers) == before[3]


def test_assets_spawn_and_despawn_between_pings_without_touching_the_world():
    host = RealtimeSimHost(SONAR, ENV, backend="host", ping_interval_s=2.0, noise_rms=0.0, adc=False)
    host.upsert_asset(AssetSpec("a", "point", target_strength_db=10.0))
    seen = []
    for k in range(int(9.0 * TICK_HZ) + 1):
        t = k / TICK_HZ
        if k == int(3.0 * TICK_HZ):
            host.upsert_asset(AssetSpec("b", "point", target_strength_db=10.0))
        if k == int(5.0 * TICK_HZ):
            host.remove_asset("a")
        assets = {}
        if "a" in host.assets:
            p, v = truth_a(t)
            assets["a"] = {"position_ned": p, "velocity_ned": v}
        if "b" in host.assets:
            p, v = truth_b(t)
            assets["b"] = {"position_ned": p, "velocity_ned": v}
        assets["ghost"] = {"position_ned": (0.0, 0.0, 0.0)}             # never upserted: counted, ignored
        for ev in host.on_tick(t, own_state(t), assets):
            seen.append((ev.t_tx, sorted(ev.assets), float(np.sqrt(np.mean(np.abs(ev.record.samples.array) ** 2)))))
    assert [s[1] for s in seen] == [["a"], ["a"], ["a", "b"], ["b"]]   # pings at 0, 2, 4, 6 (8 not complete at 9 s)
    assert seen[1][2] < seen[2][2]                                   # two echoes are more energy than one
    assert host.stats["unknown_asset_ticks"] == int(9.0 * TICK_HZ) + 1
    assert not host._retired                                          # the despawned asset's buffers are let go
    with pytest.raises(KeyError):
        host.remove_asset("a")


# --- closed loop over UDP loopback with LiveChain ------------------------------------------------------------------

def _udp_receiver():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    s.settimeout(0.2)
    return s


def test_closed_loop_over_udp_loopback_tracks_a_spawning_and_a_despawning_ship_in_ned_and_wgs84():
    frame = tp.GeoFrame((43.0, 5.0, 0.0))
    events_sock = _udp_receiver()
    host = RealtimeSimHost(SONAR, dict(ENV, frame_origin_lla=list(frame.origin_lla)), backend="host", chain=CHAIN,
                           ping_interval_s=2.0, noise_rms=1e-5, seed=5)
    bus = tp.UdpJsonTransport(listen=("127.0.0.1", 0), publish_to=events_sock.getsockname())
    result = {}
    server = threading.Thread(target=lambda: result.update(tp.serve(host, bus, frame=frame, idle_timeout_s=20.0)),
                              daemon=True)
    server.start()
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    to = bus.address
    received = []

    def drain():
        while True:
            try:
                received.append(json.loads(events_sock.recvfrom(65507)[0].decode()))
            except socket.timeout:
                return

    sender.sendto(json.dumps({"cmd": "upsert_asset", "spec": {"asset_id": "a", "kind": "point",
                                                               "target_strength_db": 10.0}}).encode(), to)
    t_end, spawn, despawn = 16.0, 4.0, 13.0
    pacer = tp.SimClock(time_scale=2.0)          # the engine sends at twice real time; the socket absorbs ping bursts
    wall0 = time.monotonic()
    for k in range(int(t_end * TICK_HZ) + 1):
        t = k / TICK_HZ
        if abs(t - spawn) < 1e-9:
            sender.sendto(json.dumps({"cmd": "upsert_asset", "spec": {"asset_id": "b", "kind": "point",
                                                                       "target_strength_db": 10.0}}).encode(), to)
        if abs(t - despawn) < 1e-9:
            sender.sendto(json.dumps({"cmd": "remove_asset", "asset_id": "a"}).encode(), to)
        assets = {}
        if t < despawn:
            p, v = truth_a(t)
            lla = frame.ned_to_lla(*p)
            assets["a"] = {"lla": [float(x) for x in lla], "velocity_ned": list(v)}         # WGS-84 in
        if t >= spawn:
            p, v = truth_b(t)
            assets["b"] = {"ned": list(p), "velocity_ned": list(v)}
        own = own_state(t)
        msg = tp.tick_message(t, {"ned": list(own["position_ned"]), "velocity_ned": list(own["velocity_ned"])}, assets)
        pacer.pace(t)
        sender.sendto(json.dumps(msg).encode(), to)
    sender.sendto(json.dumps({"cmd": "shutdown"}).encode(), to)
    server.join(timeout=120.0)
    wall = time.monotonic() - wall0
    drain()
    bus.close()
    events_sock.close()
    sender.close()
    assert result.get("reason") == "shutdown" and result["ticks"] == int(t_end * TICK_HZ) + 1
    pings = [e for e in received if e["event"] == "ping"]
    assert [e["ping_sequence"] for e in pings] == list(range(8))
    for e in pings:
        assert e["schema"] == tp.SIM_EVENT_SCHEMA
        assert e["t_publish_s"] >= e["t_window_end"] - 1e-9 >= e["t_tx"]               # causal emission
        assert ("b" in e["assets"]) == (e["t_tx"] >= spawn) and ("a" in e["assets"]) == (e["t_tx"] < despawn)
        np.testing.assert_allclose(frame.lla_to_ned(*e["ownship_lla"]), e["ownship_ned"], atol=1e-6)
    # Two confirmed movers matching truth within 5 m (NED, and through WGS-84).
    late = [e for e in pings if e["t_tx"] in (10.0, 12.0)]
    assert len(late) == 2
    for e in late:
        movers = [tr for tr in e["tracks"] if tr["kind"] == "mover"]
        assert len(movers) == 2
        for truth in (truth_a, truth_b):
            p, _ = truth(e["t_tx"])
            best = min(movers, key=lambda tr: np.hypot(tr["x"] - p[0], tr["y"] - p[1]))
            assert np.hypot(best["x"] - p[0], best["y"] - p[1]) < 5.0
            back = frame.lla_to_ned(*best["world_lla"])
            assert np.hypot(back[0] - p[0], back[1] - p[1]) < 5.0
    ids = {tr["id"] for e in late for tr in e["tracks"] if tr["kind"] == "mover"}
    assert len(ids) == 2                                              # the same two track ids ping to ping
    print(f"closed loop: {t_end:.0f} s of sim time in {wall:.1f} s wall on the host CPU (synthesis "
          f"{host.stats['synth_wall_s']:.1f} s, chain {host.stats['chain_wall_s']:.1f} s)")


def test_commands_pause_reset_trigger_and_time_scale_over_the_queue_transport():
    host = RealtimeSimHost(SONAR, ENV, backend="host", noise_rms=0.0, adc=False)
    bus = tp.QueueTransport()
    clock = tp.SimClock()
    bus.send({"cmd": "upsert_asset", "spec": {"asset_id": "a", "kind": "point", "target_strength_db": 10.0}})
    bus.send({"cmd": "pause"})
    bus.send(tp.tick_message(0.0, {"ned": [0, 0, 0]}, {"a": {"ned": [0, 250, 0]}}))       # dropped while paused
    bus.send({"cmd": "resume"})
    bus.send({"cmd": "time_scale", "value": 4.0})
    bus.send({"cmd": "trigger_ping"})
    for k in range(0, 100):
        bus.send(tp.tick_message(0.1 + k * 0.02, {"ned": [0, 0, 0]}, {"a": {"ned": [0, 250, 0]}}))
    bus.send({"cmd": "frobnicate"})
    bus.send({"cmd": "remove_asset", "asset_id": "nobody"})                              # reported, not fatal
    bus.send({"type": "tick", "sim_time_s": 5.0, "ownship": {"xyz": [0, 0, 0]}})          # malformed: reported
    bus.send({"cmd": "reset", "seed": 9})
    bus.send({"cmd": "shutdown"})
    stats = tp.serve(host, bus, clock=clock, idle_timeout_s=5.0)
    assert stats["reason"] == "shutdown" and stats["ticks"] == 100 and clock.dropped_ticks == 0
    assert clock.time_scale == 4.0 and not clock.paused
    pings = [p for p in bus.published if p.get("event") == "ping"]
    assert len(pings) == 1 and pings[0]["t_tx"] == pytest.approx(0.1)
    errors = [p["message"] for p in bus.published if p.get("event") == "error"]
    assert len(errors) == 3 and "frobnicate" in errors[0] and "nobody" in errors[1] and "xyz" in errors[2]
    assert stats["errors"] == 3
    assert host.seed == 9 and host.assets == {} and host.sim_time_s is None
    with pytest.raises(ValueError):
        tp.SimClock(0.0)


# --- passive chunks ------------------------------------------------------------------------------------------------

PASSIVE_SONAR = {"name": "flank_32", "overrides": {
    "array": {"count": 8, "pitch": 0.094},
    "transmit": {"waveform": {"type": "cw", "f_start": 5000.0, "f_stop": 5000.0, "duration": 0.01, "window_alpha": 0.0,
                              "source_level_db_rms": 190.0}},
    "receive": {"kind": "real", "sample_rate": 16000.0, "window": {"range": [0.0, 1000.0]}}}}
SHIP = {"type": "ship_signature", "speed_kts": 12.0, "length_m": 120.0, "shaft_rpm": 150.0, "n_blades": 5,
        "demon_depth": 0.4, "cavitation_band": [200.0, 2000.0],
        "machinery": {"fundamental_hz": 1100.0, "harmonics_db": [None, None, None, None, 160.0]}}


def _passive_run(chunk_s: float, overlap_s: float = 0.05):
    host = RealtimeSimHost(PASSIVE_SONAR, {"sound_speed": C, "temperature": 12.0, "salinity": 35.0},
                           stream_mode="passive_chunks", chunk_duration_s=chunk_s, chunk_overlap_s=overlap_s, adc=False,
                           backend="host", seed=3)
    host.upsert_asset(AssetSpec("ship", "passive_source", radiated_noise=SHIP))
    out = []
    for k in range(int(5.2 * TICK_HZ) + 1):
        t = k / TICK_HZ
        for ev in host.on_tick(t, {"position_ned": (0.0, 0.0, 30.0)},
                               {"ship": {"position_ned": (-200.0 + 6.0 * t, 400.0, 5.0), "velocity_ned": (6.0, 0.0, 0.0)}}):
            assert ev.sim_time_s >= ev.t_window_end + overlap_s - 1e-9                    # causal
            out.append(ev)
    return out


def test_passive_chunks_stitch_into_one_continuous_record():
    fs = 16000.0
    mono_ev = _passive_run(5.0)
    assert len(mono_ev) == 1
    mono = mono_ev[0].record.samples.array
    chunks = _passive_run(0.5)
    assert [e.sequence for e in chunks] == list(range(10))
    assert all(e.record.samples.n_samples == 8000 and e.record.samples.start_time == 0.0 for e in chunks)
    assert [e.t_tx for e in chunks] == pytest.approx([0.5 * k for k in range(10)])
    stitched = np.concatenate([e.record.samples.array for e in chunks], axis=1)
    assert stitched.shape == mono.shape == (8, 80000)

    # 1. No boundary splatter: off-tone power in 3-8 kHz (above the 0.2-2 kHz cavitation band) equals one record's.
    f, p_st = welch(stitched, fs, nperseg=4000)
    _, p_mo = welch(mono, fs, nperseg=4000)
    off = (f > 3000.0) & (f < 8000.0) & (np.abs(f - 5510.0) > 100.0)
    ratio = float(p_st[:, off].sum() / p_mo[:, off].sum())
    assert 0.5 < ratio < 2.0
    # Without the crossfade the independently drawn noise steps at every boundary (what the overlap is for).
    hard = np.concatenate([e.record.samples.array for e in _passive_run(0.5, overlap_s=0.0)], axis=1)
    _, p_hard = welch(hard, fs, nperseg=4000)
    assert float(p_hard[:, off].sum() / p_mo[:, off].sum()) > 1.0e+3

    # 2. Tonal SNR (Doppler-shifted 5.5 kHz machinery line) within 0.2 dB, and the line itself continuous.
    peak = int(np.argmax(np.where((f > 5400) & (f < 5600), p_mo.mean(0), 0)))
    band = (f > 5000.0) & (f < 6000.0) & (np.abs(f - f[peak]) > 30.0)
    snr = [10 * np.log10(p[:, peak].sum() / p[:, band].mean(axis=1).sum()) for p in (p_st, p_mo)]
    sos = butter(4, [5400.0, 5600.0], btype="band", fs=fs, output="sos")
    tone_st, tone_mo = sosfiltfilt(sos, stitched, axis=1), sosfiltfilt(sos, mono, axis=1)
    mid = slice(8000, 72000)
    rel = np.sqrt(np.mean((tone_st[:, mid] - tone_mo[:, mid]) ** 2) / np.mean(tone_mo[:, mid] ** 2))
    assert rel < 1e-3
    # 3. Bearing of the line from the end-element phase difference, per chunk: within 0.05 deg.
    h_st, h_mo = hilbert(tone_st, axis=1), hilbert(tone_mo, axis=1)
    lam = C / f[peak]
    for k in range(1, 9):
        sl = slice(k * 8000 + 400, (k + 1) * 8000 - 400)
        b = [np.degrees(np.arcsin(np.angle(np.mean(h[7, sl] * np.conj(h[0, sl]))) * lam / (2 * np.pi * 7 * 0.094)))
             for h in (h_st, h_mo)]
        assert abs(b[0] - b[1]) < 0.05
    # 4. DEMON: the blade rate (5 blades x 2.5 Hz, Doppler-shifted) from the cavitation band's envelope.
    sos_c = butter(4, [300.0, 1800.0], btype="band", fs=fs, output="sos")
    rates = []
    for x in (stitched, mono):
        env = np.abs(hilbert(sosfiltfilt(sos_c, x[0])))
        spec = np.abs(np.fft.rfft(env - env.mean()))
        fr = np.fft.rfftfreq(len(env), 1.0 / fs)
        m = (fr > 5.0) & (fr < 40.0)
        rates.append(fr[m][np.argmax(spec[m])])
    assert rates[0] == rates[1] and abs(rates[0] - 12.5) < 0.3
    print(f"passive chunks: off-tone power ratio {ratio:.3f} (no crossfade: "
          f"{float(p_hard[:, off].sum() / p_mo[:, off].sum()):.3g}), tonal SNR {snr[0]:.2f} vs {snr[1]:.2f} dB, "
          f"line rel. RMS {rel:.2e}, DEMON {rates[0]:.2f} Hz")
    assert abs(snr[0] - snr[1]) < 0.2


# --- GSFB frames ---------------------------------------------------------------------------------------------------

def test_gsfb_frames_are_causal_and_the_board_emulators_bytes():
    from gpusonar.sources.flank_stream import FlankBoardEmulator, PingAssembler, decode_header
    sonar = {"name": "flank_32", "overrides": {"array": {"count": 8}, "receive": {"sample_rate": 32000.0,
                                                                                 "window": {"range": [100.0, 400.0]}}}}
    host = RealtimeSimHost(sonar, ENV, backend="host", ping_interval_s=2.0, stream_mode="gsfb_frames", noise_rms=1e-5)
    host.upsert_asset(AssetSpec("a", "point", target_strength_db=10.0))
    blocks, records = [], []
    for k in range(int(6.0 * TICK_HZ) + 1):
        t = k / TICK_HZ
        p, v = truth_a(t)
        for ev in host.on_tick(t, own_state(t), {"a": {"position_ned": p, "velocity_ned": v}}):
            if ev.kind == "ping":
                records.append(ev.record)
            else:
                for b in ev.frames:
                    h = decode_header(b)
                    # never ahead of the sim clock
                    assert (h["sample_index"] + h["n_samples"]) / 32000.0 <= ev.sim_time_s + 1e-9
                blocks.extend(ev.frames)
    assert len(records) == 3 and len(blocks) > 0
    emu = FlankBoardEmulator(records, ping_interval=None)
    ref = list(emu.blocks())
    # The emulator stops two blocks after the last window; the live stream runs on with zeros to the sim clock.
    assert len(blocks) >= len(ref) and blocks[:len(ref)] == ref
    from gpusonar.sources.flank_stream import decode_block
    assert all(not decode_block(b)["counts"].any() for b in blocks[len(ref):])
    asm = PingAssembler(host.sonar, sound_speed=C)
    out = []
    for b in blocks:
        out.extend(asm.feed(b))
    assert len(out) == 3
    for got, want in zip(out, records):
        np.testing.assert_allclose(got.samples.array, want.samples.array, rtol=0, atol=2.5 / 2 ** 23)
    with pytest.raises(ValueError, match="real passband"):
        RealtimeSimHost({"name": "flank_32", "overrides": {"receive": {"kind": "baseband", "sample_rate": 8000.0}}},
                        ENV, backend="host", stream_mode="gsfb_frames")


# --- wake ribbons --------------------------------------------------------------------------------------------------

def test_wake_ribbon_grows_prunes_keeps_its_speckle_and_holds_the_plume_integral():
    from scipy.special import erf

    from gpusonar.sim.wakes import _unit_void_depth_tables
    cfg = {"beam_m": 10.0, "draft_m": 4.0, "duration_s": 40.0, "decay_time_s": 30.0, "void_fraction_0": 1.0e-5,
           "scatterers_per_segment": 64, "ribbon_spacing_s": 1.0}
    rib = WakeRibbon(cfg, seed=11)
    speed = 6.0
    for k in range(0, 301):
        t = k * 0.2
        rib.append(t, (speed * t, 0.0, 2.0), (speed, 0.0, 0.0))
        if k == 150:
            pos30, amp30 = rib.scatterers_at(t, 120.0e+3, C)
    assert rib.samples[-1][0] == pytest.approx(60.0) and 60.0 - rib.samples[1][0] <= 40.0 + 1e-9
    assert not rib.append(61.0, (0.0, 0.0, 50.0), (speed, 0.0, 0.0))    # submerged: no wake
    assert not rib.append(61.5, (0.0, 0.0, 2.0), (0.5, 0.0, 0.0))       # too slow: no wake
    # The speckle of a segment is the same at a later ping (its scatterers are seeded by its index); its geometry ages.
    pos60, amp60 = rib.scatterers_at(60.0, 120.0e+3, C)
    m = cfg["scatterers_per_segment"]
    k0 = rib.samples[0][4]
    for k in range(k0 + 2, 29):
        a30, a60 = amp30[k * m:(k + 1) * m], amp60[(k - k0) * m:(k - k0 + 1) * m]
        live = (np.abs(a30) > 0) & (np.abs(a60) > 0)
        assert live.sum() > m // 2
        np.testing.assert_allclose(np.angle(a30[live]), np.angle(a60[live]), atol=1e-12)
        assert not np.allclose(pos30[k * m:(k + 1) * m], pos60[(k - k0) * m:(k - k0 + 1) * m])
    # Expected intensity sum = volume integral of s_v over the plume ages present (quadrature; ours).
    t_now = 60.0
    _, rms = rib.scatterers_at(t_now, 120.0e+3, C, speckle=False)
    got = float(np.sum(np.abs(rms) ** 2))
    tau = np.linspace(t_now - rib.samples[-1][0], min(t_now - rib.samples[0][0], 40.0), 2001)
    ts = max(10.0 / speed, 1.0)
    w = 1.5 * 10.0 * (1.0 + tau / ts) ** 0.28
    h = 8.0 * np.exp(-tau / 90.0)
    z_grid, sv_1, _ = _unit_void_depth_tables(120.0e+3, C, max_depth_m=60.0)
    per_tau = []
    for wi, hi, ti in zip(w, h, tau):
        z = np.linspace(0.0, 6.0 * hi, 400)
        y_int = wi * np.sqrt(np.pi / 2.0) * erf(3.0 / np.sqrt(2.0))
        per_tau.append(1.0e-5 * np.exp(-ti / 30.0) * y_int * np.trapezoid(np.exp(-z / hi) * np.interp(z, z_grid, sv_1), z))
    want = speed * float(np.trapezoid(per_tau, tau))
    assert got == pytest.approx(want, rel=0.05)
    # In a ping: the host adds the ribbon of an asset with wake_config.
    host = RealtimeSimHost(SONAR, ENV, backend="host")
    host.upsert_asset(AssetSpec("ship", "point", target_strength_db=20.0, wake_config=cfg))
    for k in range(0, 101):
        t = k * 0.1
        host.on_tick(t, own_state(t), {"ship": {"position_ned": (speed * t, 250.0, 2.0), "velocity_ned": (speed, 0, 0)}})
    scene, tbufs = host.build_ping_scene(10.0, ["ship"])
    assert list(tbufs) == [0] and len(scene) == 1 + 10 * 64 and scene.labels == ["asset:ship", "wake:ship"]


# --- own-rays cache ------------------------------------------------------------------------------------------------

def _grid_provider():
    from gpusonar.sim import bellhop as bh
    from gpusonar.sim.engine import HAVE_CPP
    from gpusonar.sim.own_rays import OwnRaysProvider
    if not HAVE_CPP:
        pytest.skip("needs the C++ simulator (the NumPy own tracer is too slow for this test)")
    env = bh.OceanEnvironment(depth=100.0, sound_speed=1500.0, bottom_speed=1700.0, bottom_density=1.8,
                              bottom_attenuation=0.5, ssp_depth=[0.0, 30.0, 100.0], ssp_speed=[1500.0, 1490.0, 1495.0])
    return OwnRaysProvider(env, 5000.0, max_range=600.0, range_step=10.0, depth_step=2.0, own_rays=81, own_step=15.0,
                           engine="cpp")


def test_quantized_own_rays_cache_bins_corrects_bounds_and_prewarms():
    from gpusonar.sim.own_rays_cache import QuantizedRaysProvider
    from gpusonar.sim.propagation import make_provider
    with pytest.raises(TypeError):
        QuantizedRaysProvider(make_provider("free_field", C))
    exact = _grid_provider()
    cache = QuantizedRaysProvider(_grid_provider(), dz_quantum=0.5, max_entries=3)
    pts = np.array([[500.0, 0.0, 40.0], [300.0, 100.0, 60.0], [450.0, -80.0, 20.0]])
    def matched_errors(a, b):
        # per point: each valid arrival of `a` against `b`'s arrival of the same bounce history nearest in delay
        out = []
        for i in range(len(pts)):
            for j in np.flatnonzero(a.valid[i]):
                same = b.valid[i] & (b.n_surface[i] == a.n_surface[i, j]) & (b.n_bottom[i] == a.n_bottom[i, j])
                if same.any():
                    out.append(float(np.min(np.abs(b.delay[i][same] - a.delay[i, j]))))
        return np.array(out)

    for z in (30.0, 30.2, 29.8, 30.24):
        e = exact.eigenrays([0.0, 0.0, z], pts)
        err = matched_errors(cache.eigenrays([0.0, 0.0, z], pts), e)
        assert len(err) >= 3 * len(pts) and err.max() < 2.0e-6
        if z != 30.0:
            # Same arrivals as the bin centre's (30.0 m), delays corrected to the true depth to first order.
            raw = matched_errors(cache.inner.eigenrays([0.0, 0.0, 30.0], pts), e)
            assert err.max() < 0.25 * raw.max()
    assert cache.stats["misses"] == 1 and cache.stats["hits"] == 3 and cache.cached_bins() == [30.0]
    # Bounded: three bins kept, the least recently used dropped from the wrapped provider's own cache too.
    for z in (31.0, 32.0, 33.0):
        cache.eigenrays([0.0, 0.0, z], pts)
    assert cache.cached_bins() == [31.0, 32.0, 33.0] and 30.0 not in cache.inner._cache
    assert cache.stats["evictions"] == 1
    # Pre-warm: a diving ownship builds the next bin in the background; the tick then finds it ready.
    fut = cache.note_ownship(33.1, 0.4)
    assert fut is not None
    fut.result(timeout=30.0)
    misses = cache.stats["misses"]
    cache.eigenrays([0.0, 0.0, 33.45], pts)
    assert cache.stats["misses"] == misses and 33.5 in cache.cached_bins()
    assert cache.note_ownship(33.1, 0.01) is None                    # level flight: nothing to pre-warm
    # Several threads at once: no double build, same answers.
    outs = [None] * 4

    def ask(i):
        outs[i] = cache.eigenrays([0.0, 0.0, 40.1], pts).delay

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert all(np.array_equal(outs[0], o) for o in outs[1:])
    assert cache.stats["misses"] == misses + 1
    # Attributes not about moved sources are the wrapped provider's.
    assert cache.frequency == 5000.0 and cache.tier == "eigenray"
    cache.close()


# --- tiled world texture -------------------------------------------------------------------------------------------

def test_tiled_world_texture_is_world_texture_bit_for_bit_with_bounded_tiles():
    from gpusonar.sim.reverb import TiledWorldTexture, WorldTexture
    rng = np.random.default_rng(4)
    for dec in (None, 7.0):
        ref = WorldTexture(77, 1.5, 20.0, decorrelation_time_s=dec, scenario_time=3.3)
        tiled = TiledWorldTexture(77, 1.5, 20.0, decorrelation_time_s=dec, scenario_time=3.3, tile_nodes=16, max_tiles=40)
        for _ in range(3):
            x, y = rng.uniform(-4000, 4000, 5000), rng.uniform(-4000, 4000, 5000)
            assert np.array_equal(ref.gaussian_xy(x, y), tiled.gaussian_xy(x, y))
            assert np.array_equal(ref.evaluate_xy(x, y), tiled.evaluate_xy(x, y))
        assert len(tiled._tiles) <= 40
    # Across tile seams on a fine line, and along a long track with eviction behind the ownship.
    ref = WorldTexture(5, 0.8, 12.0)
    tiled = TiledWorldTexture(5, 0.8, 12.0, tile_nodes=8, max_tiles=10_000)
    xs = np.linspace(-3.0 * tiled.tile_size_m[0], 3.0 * tiled.tile_size_m[0], 4001)
    assert np.array_equal(ref.gaussian_xy(xs, 0.37 * xs), tiled.gaussian_xy(xs, 0.37 * xs))
    peak = 0
    for k in range(60):
        cx = 100.0 * k
        x, y = cx + rng.uniform(-300, 300, 2000), rng.uniform(-300, 300, 2000)
        assert np.array_equal(ref.gaussian_xy(x, y), tiled.gaussian_xy(x, y))
        tiled.evict_far((cx, 0.0), 2.0 * 300.0)
        peak = max(peak, len(tiled._tiles))
    tx, ty = tiled.tile_size_m
    bound = np.pi * (600.0 + np.hypot(tx, ty)) ** 2 / (tx * ty)        # tiles that can touch the kept disc
    assert peak < bound and tiled.tile_stats["evicted"] > 0


# --- geodesy -------------------------------------------------------------------------------------------------------

def test_wgs84_frame_round_trip_depth_and_reanchor():
    frame = tp.GeoFrame((45.0, -60.0, 0.0))
    pts = np.array([[30000.0, -20000.0, 50.0], [100.0, 5.0, 3.0], [-25000.0, 25000.0, 0.0], [0.0, 0.0, 10.0]])
    lla = frame.ned_to_lla(pts[:, 0], pts[:, 1], pts[:, 2])
    np.testing.assert_allclose(frame.lla_to_ned(lla[:, 0], lla[:, 1], lla[:, 2]), pts, atol=1e-6)
    np.testing.assert_allclose(lla[3], [45.0, -60.0, 10.0], atol=1e-12)
    assert lla[0, 2] == pytest.approx(50.0)                         # z is depth below the surface, not tangent-plane down
    # One degree of latitude north: the tangent-plane north component is the meridian arc (integral of the WGS-84
    # radius of curvature M(phi)) shortened by about R theta^3 / 6 (~6 m; ours).
    d = frame.lla_to_ned(46.0, -60.0, 0.0)
    phi = np.radians(np.linspace(45.0, 46.0, 2001))
    e2 = tp.WGS84_E2
    arc = float(np.trapezoid(tp.WGS84_A_M * (1 - e2) / (1 - e2 * np.sin(phi) ** 2) ** 1.5, phi))
    assert 0.0 < arc - d[0] < 10.0 and abs(d[1]) < 1e-6
    assert frame.needs_reanchor((20000.0, 16000.0, 0.0)) and not frame.needs_reanchor((20000.0, 10000.0, 0.0))
    new = frame.reanchored((26000.0, 3000.0, 0.0))
    moved = new.transform_from(frame, pts)
    lla_new = new.ned_to_lla(moved[:, 0], moved[:, 1], moved[:, 2])
    np.testing.assert_allclose(lla_new[:, :2], lla[:, :2], atol=1e-10)
    np.testing.assert_allclose(new.transform_from(frame, [[26000.0, 3000.0, 7.0]])[0], [0.0, 0.0, 7.0], atol=1e-6)
    with pytest.raises(ValueError, match="frame origin"):
        tp.state_from_message({"lla": [45.0, -60.0, 0.0]}, 0.0, None)
    with pytest.raises(ValueError, match="exactly one"):
        tp.state_from_message({"lla": [45.0, -60.0, 0.0], "ned": [0, 0, 0]}, 0.0, frame)


# --- payloads, transports, the tool --------------------------------------------------------------------------------

def test_image_frames_round_trip_and_oversize_udp_is_refused():
    power = np.random.default_rng(0).random((64, 128)).astype(np.float32)
    header, data = tp.image_frame("fls", 3.5, {"ranges_m": [5.0, 50.0], "bearings_deg": [-60.0, 60.0]}, power)
    assert header["schema"] == tp.IMAGE_FRAME_SCHEMA and header["shape"] == [64, 128]
    np.testing.assert_array_equal(tp.decode_image_frame(header, data), power)
    h2, d2 = tp.unpack_image_datagram(tp.pack_image_datagram(header, data))
    assert h2 == header and d2 == data
    with pytest.raises(ValueError):
        tp.image_frame("sss", 0.0, {}, power)
    sink = _udp_receiver()
    bus = tp.UdpJsonTransport(publish_to=sink.getsockname())
    try:
        with pytest.raises(ValueError, match="datagram"):
            bus.publish_image(*tp.image_frame("sas", 0.0, {}, np.zeros((256, 256), dtype=np.float32)))
        bus.publish_image(header, data)
        assert tp.unpack_image_datagram(sink.recvfrom(65507)[0])[0] == header
    finally:
        bus.close()
        sink.close()
    try:
        import zmq  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="pyzmq"):
            tp.ZmqTransport("tcp://127.0.0.1:1", "tcp://127.0.0.1:2")


def test_stdio_transport_and_the_tool_run_a_ping_and_stop_at_end_of_input():
    lines = [{"cmd": "upsert_asset", "spec": {"asset_id": "a", "kind": "point", "target_strength_db": 10.0}},
             {"cmd": "trigger_ping"}]
    for k in range(0, 90):
        t = 0.02 * k
        lines.append(tp.tick_message(t, {"ned": [0.0, 0.0, 0.0]}, {"a": {"ned": [0.0, 250.0, 0.0]}}))
    text = "\n".join(json.dumps(m) for m in lines) + "\nnot json\n"
    out = io.StringIO()
    bus = tp.StdioJsonTransport(io.StringIO(text), out)
    host = RealtimeSimHost(SONAR, ENV, backend="host", noise_rms=0.0, adc=False)
    stats = tp.serve(host, bus, idle_timeout_s=10.0)
    assert stats["reason"] == "shutdown" and stats["ticks"] == 90 and bus.bad_lines == 1
    events = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [e["event"] for e in events] == ["ping"] and events[0]["t_publish_s"] >= events[0]["t_window_end"]

    env = dict(os.environ, PYTHONPATH=str(ROOT / "python"), OMP_NUM_THREADS="1")
    proc = subprocess.run([sys.executable, str(ROOT / "tools" / "sonar_sim_host.py"), "--sonar", "flank_32",
                           "--sonar-overrides", json.dumps(SONAR["overrides"]), "--environment", json.dumps(ENV),
                           "--backend", "host", "--origin-lla", "43.0,5.0", "--idle-timeout", "30"],
                          input=text, capture_output=True, text=True, timeout=300, env=env, cwd=str(ROOT))
    assert proc.returncode == 0, proc.stderr[-2000:]
    got = [json.loads(x) for x in proc.stdout.splitlines()]
    assert [e["event"] for e in got] == ["ping"]
    assert got[0]["ownship_lla"] == pytest.approx([43.0, 5.0, 0.0])
    assert json.loads(proc.stderr.strip().splitlines()[-1])["stopped"]["reason"] == "shutdown"
