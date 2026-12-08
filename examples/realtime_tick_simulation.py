#!/usr/bin/env python3
"""Real-time tick-driven simulation host, end to end on a CPU (RTSIM-2..4, sonar-eau0; well under a minute).

A scripted "external world" ticks at 50 Hz for 16 s of sim time: the ownship makes 1.5 m/s along its 32-element flank
array, ship `alpha` crosses at 3 m/s from the start and is despawned at t = 13 s, ship `bravo` is spawned at t = 4 s.
Ticks give `alpha` in WGS-84 (lat, lon, depth) and `bravo` in NED, through the in-process transport
(`gpusonar.sim.transport.QueueTransport`); `tools/sonar_sim_host.py` runs the same loop behind stdio, UDP or ZeroMQ.
The host transmits every 2 s, publishes each ping once its receive window has closed, and runs the LiveChain on it:
the printout shows the causal publication time, the confirmed tracks in NED and WGS-84, and the wall-clock cost.
A second part listens to a passing ship in 0.5 s passive chunks that join into one continuous stream.

The geometry, levels and chain settings are those of tests/python/test_live.py (placeholders, as the flank_32 sonar's
own `unconfirmed` keys say); the spawn and despawn times are shortened from the task's 15 s / 65 s so the example stays
short.

    PYTHONPATH=python python3 examples/realtime_tick_simulation.py
"""

from __future__ import annotations

import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))

from gpusonar.sim import transport as tp  # noqa: E402
from gpusonar.sim.realtime_host import AssetSpec, RealtimeSimHost  # noqa: E402

C = 1500.0
SONAR = {"name": "flank_32", "overrides": {"receive": {"window": {"range": [100.0, 400.0]}}}}
CHAIN = {"bearings_deg": [-40.0, 40.0, 1.0], "range_cell_m": 1.0, "cfar": {"pfa": 1e-6, "guard_m": 15.0, "train_m": 50.0},
         "min_snr_db": 12.0, "backend": "host",
         "tracker": {"range_sigma": 3.0, "bearing_sigma_deg": 1.0, "confirm_hits": 3, "max_misses": 2},
         "classify": {"min_speed": 1.0, "static_speed": 0.6, "max_fit_rms": 10.0, "multipath": None}}
TICK_HZ, T_END, SPAWN, DESPAWN = 50.0, 16.0, 4.0, 13.0


def alpha(t):
    return np.array([40.0 - 3.0 * t, 250.0, 0.0]), [-3.0, 0.0, 0.0]


def bravo(t):
    return np.array([-60.0 + 2.0 * (t - SPAWN), 320.0, 0.0]), [2.0, 0.0, 0.0]


def active_part() -> None:
    frame = tp.GeoFrame((43.0, 5.0, 0.0))
    host = RealtimeSimHost(SONAR, {"sound_speed": C, "frame_origin_lla": list(frame.origin_lla)}, backend="auto",
                           chain=CHAIN, ping_interval_s=2.0, noise_rms=1e-5, seed=5)
    bus = tp.QueueTransport()
    bus.send({"cmd": "upsert_asset", "spec": {"asset_id": "alpha", "kind": "point", "target_strength_db": 10.0}})
    for k in range(int(T_END * TICK_HZ) + 1):
        t = k / TICK_HZ
        if abs(t - SPAWN) < 1e-9:
            bus.send({"cmd": "upsert_asset", "spec": {"asset_id": "bravo", "kind": "point", "target_strength_db": 10.0}})
        if abs(t - DESPAWN) < 1e-9:
            bus.send({"cmd": "remove_asset", "asset_id": "alpha"})
        assets = {}
        if t < DESPAWN:
            p, v = alpha(t)
            assets["alpha"] = {"lla": [float(x) for x in frame.ned_to_lla(*p)], "velocity_ned": v}
        if t >= SPAWN:
            p, v = bravo(t)
            assets["bravo"] = {"ned": list(p), "velocity_ned": v}
        bus.send(tp.tick_message(t, {"ned": [1.5 * t, 0.0, 0.0], "velocity_ned": [1.5, 0.0, 0.0]}, assets))
    bus.send({"cmd": "shutdown"})
    wall0 = time.perf_counter()
    stats = tp.serve(host, bus, frame=frame, idle_timeout_s=5.0)
    wall = time.perf_counter() - wall0
    print(f"active: {stats['ticks']} ticks over {T_END:.0f} s of sim time in {wall:.1f} s of wall time "
          f"(synthesis {host.stats['synth_wall_s']:.1f} s, chain {host.stats['chain_wall_s']:.1f} s; backend "
          f"{str(host.backend).split('.')[-1]})")
    for e in bus.published:
        movers = [tr for tr in e["tracks"] if tr["kind"] == "mover"]
        line = ", ".join(f"#{tr['id']} ({tr['x']:.1f}, {tr['y']:.1f}) m = ({tr['world_lla'][0]:.6f}, "
                         f"{tr['world_lla'][1]:.6f})" for tr in movers)
        print(f"  ping {e['ping_sequence']}  t_tx {e['t_tx']:5.2f} s  window end {e['t_window_end']:5.2f} s  "
              f"published {e['t_publish_s']:5.2f} s  assets {e['assets']}  movers: {line or '-'}")
    last = bus.published[-2]
    for name, truth in (("alpha", alpha), ("bravo", bravo)):
        p, _ = truth(last["t_tx"])
        best = min(last["tracks"], key=lambda tr: np.hypot(tr["x"] - p[0], tr["y"] - p[1]))
        print(f"  {name} at t_tx {last['t_tx']:.0f} s: track #{best['id']} is "
              f"{np.hypot(best['x'] - p[0], best['y'] - p[1]):.2f} m from the truth")
    host.close()


def passive_part() -> None:
    sonar = {"name": "flank_32", "overrides": {
        "array": {"count": 8},
        "transmit": {"waveform": {"type": "cw", "f_start": 5000.0, "f_stop": 5000.0, "duration": 0.01,
                                  "source_level_db_rms": 190.0}},
        "receive": {"kind": "real", "sample_rate": 16000.0, "window": {"range": [0.0, 1000.0]}}}}
    ship = {"type": "ship_signature", "speed_kts": 12.0, "length_m": 120.0, "shaft_rpm": 150.0, "n_blades": 5,
            "demon_depth": 0.4, "cavitation_band": [200.0, 2000.0],
            "machinery": {"fundamental_hz": 1100.0, "harmonics_db": [None, None, None, None, 160.0]}}
    host = RealtimeSimHost(sonar, {"sound_speed": C}, backend="auto", stream_mode="passive_chunks",
                           chunk_duration_s=0.5, adc=False, seed=3)
    host.upsert_asset(AssetSpec("merchant", "passive_source", radiated_noise=ship))
    chunks = []
    for k in range(int(3.1 * TICK_HZ) + 1):
        t = k / TICK_HZ
        chunks += host.on_tick(t, {"position_ned": (0.0, 0.0, 30.0)},
                               {"merchant": {"position_ned": (-200.0 + 6.0 * t, 400.0, 5.0), "velocity_ned": (6.0, 0.0, 0.0)}})
    x = np.concatenate([e.record.samples.array for e in chunks], axis=1)
    print(f"passive: {len(chunks)} chunks of 0.5 s ({x.shape[1]} samples on one clock), each published "
          f"{min(e.sim_time_s - e.t_window_end for e in chunks) * 1e3:.0f} ms or more after it ends; "
          f"RMS per chunk {', '.join(f'{np.sqrt(np.mean(e.record.samples.array ** 2)):.2e}' for e in chunks)}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    active_part()
    passive_part()
    print(f"total {time.perf_counter() - t0:.1f} s")
