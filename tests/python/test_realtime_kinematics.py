"""Tests for RTSIM-1 non-stop-and-hop maneuvering ownship & reflector kinematics.

Covers:
1. C++ PoseRingBuffer Python bindings: C^1 cubic Hermite position/velocity/acceleration,
   yaw unwrap across +/-pi, retarded wave-intercept hit delay, and INS slicing.
2. Exact 3-D Fermat ray-triad & mirror reflector Doppler projection (`exact_ray_doppler=True`),
   held equal between C++ (`paths.cpp`) and NumPy (`propagation.py`):
   - Direct free-field identity (`v_eff == v_tgt`).
   - 1-bounce surface/bottom vertical mirror (`(vx, vy, -vz)` fixing vertical diving Doppler sign).
   - Refracted Snell / curved SSP Fermat travel-time derivative (`dtau/dt = (v_tgt . u_arr) / c_tgt`).
3. Long-range retarded target hit-time (`t_hit = t_tx + t_s`) + intra-ping target acceleration
   (`q_accel`, `p_accel`) eliminating 40-80 m outbound stop-and-hop range lag without double-counting motion.
4. Sub-ping maneuvering ownship `record.navigation.ins` synthesis in Stage A1 (`arrival_time_ext`)
   matching ground-truth curved array turn phase & arrival time and falling back 0-ULP when inactive.
"""

from __future__ import annotations

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import _gpusonar as core
from gpusonar.sim import propagation, simulator
from gpusonar.sim.scene import Scene
from gpusonar.sonar import SonarModel


def test_pose_ring_buffer_hermite_unwrap_and_retarded_hit():
    buf = core.PoseRingBuffer(25.0)
    assert buf.empty()

    # Smooth cubic polynomial trajectory + yaw sweep across +pi -> -pi
    omega = 0.5
    for k in range(41):
        t = 0.1 * k
        x = 1.5 * t**3 - 2.0 * t**2 + 4.0 * t + 100.0
        vx = 4.5 * t**2 - 4.0 * t + 4.0
        y = -0.25 * t**3 + 3.0 * t
        vy = -0.75 * t**2 + 3.0
        z = 40.0 + 0.2 * t**2
        vz = 0.4 * t
        yaw = ((2.9 + omega * t + np.pi) % (2.0 * np.pi)) - np.pi
        buf.push_state(t, position=(x, y, z), rpy=(0.0, 0.0, yaw), velocity=(vx, vy, vz), rates=(0.0, 0.0, omega))

    assert buf.size() == 41
    for t in (0.15, 0.63, 1.48, 2.77, 3.62):
        p = buf.at(t)
        np.testing.assert_allclose(
            p.position,
            (1.5 * t**3 - 2.0 * t**2 + 4.0 * t + 100.0, -0.25 * t**3 + 3.0 * t, 40.0 + 0.2 * t**2),
            atol=1e-10,
        )
        np.testing.assert_allclose(
            p.velocity,
            (4.5 * t**2 - 4.0 * t + 4.0, -0.75 * t**2 + 3.0, 0.4 * t),
            atol=1e-9,
        )
        np.testing.assert_allclose(
            p.acceleration,
            (9.0 * t - 4.0, -1.5 * t, 0.4),
            atol=1e-8,
        )
        expected_yaw = ((2.9 + omega * t + np.pi) % (2.0 * np.pi)) - np.pi
        yaw_err = ((p.rpy[2] - expected_yaw + np.pi) % (2.0 * np.pi)) - np.pi
        assert abs(yaw_err) < 1e-11

    # Retarded hit delay on constant-velocity receding target at 6000 m, 10 m/s
    tbuf = core.PoseRingBuffer(30.0)
    for k in range(101):
        t = 0.1 * k
        tbuf.push_state(t, position=(6000.0 + 10.0 * t, 0.0, 50.0), velocity=(10.0, 0.0, 0.0))
    ts = tbuf.retarded_hit_delay(0.5, (0.0, 0.0, 50.0), 1500.0, passes=5)
    expected_ts = (6000.0 + 10.0 * 0.5) / (1500.0 - 10.0)
    assert abs(ts - expected_ts) < 1e-9

    ins = buf.slice_ins(0.5, 2.5, dt_resample=0.25)
    assert len(ins) == 9
    assert abs(ins[0].t - 0.0) < 1e-12
    assert abs(ins[-1].t - 2.0) < 1e-12


def test_exact_ray_doppler_cpp_equals_numpy_across_direct_mirror_and_refracted():
    tx = np.array([0.0, 0.0, 30.0])
    rx = np.array([0.0, 2.0, 30.0])
    points = np.array([[400.0, 80.0, 70.0], [650.0, -120.0, 90.0]], dtype=float)
    amps = np.array([1.0 + 0.0j, 0.5 - 0.2j])
    # Purely vertical diving velocity on point 0, 3-D oblique velocity on point 1
    vels = np.array([[0.0, 0.0, 6.0], [4.0, -3.0, 5.0]], dtype=float)

    # 1. ImageSourceProvider (direct + surface bounce + bottom bounce): C++ vs NumPy parity & mirror sign
    prov_img_cpp = propagation.ImageSourceProvider(
        1500.0, surface_z=0.0, bottom_z=150.0, bottom_coefficient=0.5, max_order=1, engine="cpp"
    )
    prov_img_np = propagation.ImageSourceProvider(
        1500.0, surface_z=0.0, bottom_z=150.0, bottom_coefficient=0.5, max_order=1, engine="numpy"
    )
    q_c, p_c, a_c, vq_c, vp_c = propagation.two_way_paths(
        prov_img_cpp, tx, rx, points, amps, velocities=vels, engine="cpp", exact_ray_doppler=True
    )
    q_n, p_n, a_n, vq_n, vp_n = propagation.two_way_paths(
        prov_img_np, tx, rx, points, amps, velocities=vels, engine="numpy", exact_ray_doppler=True
    )
    np.testing.assert_allclose(q_c, q_n, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p_c, p_n, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(a_c, a_n, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vq_c, vq_n, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vp_c, vp_n, rtol=1e-12, atol=1e-12)

    # Point 0 has rays: ray 0 = direct, ray 1 = surface bounce, ray 2 = bottom bounce -> 9 pairs first.
    # Direct-direct pair (index 0): vq == [0, 0, +6]
    np.testing.assert_allclose(vq_c[0], [0.0, 0.0, 6.0], atol=1e-12)
    np.testing.assert_allclose(vp_c[0], [0.0, 0.0, 6.0], atol=1e-12)
    # Surface-surface pair (ray 1 out, ray 1 back -> pair index 1*3 + 1 = 4): mirrored vertical velocity [0, 0, -6]!
    np.testing.assert_allclose(vq_c[4], [0.0, 0.0, -6.0], atol=1e-12)
    np.testing.assert_allclose(vp_c[4], [0.0, 0.0, -6.0], atol=1e-12)
    # Direct-out, surface-back pair (index 0*3 + 1 = 1): vq_z = +6, vp_z = -6!
    np.testing.assert_allclose(vq_c[1], [0.0, 0.0, 6.0], atol=1e-12)
    np.testing.assert_allclose(vp_c[1], [0.0, 0.0, -6.0], atol=1e-12)

    # 2. Snell SedimentProvider refracted ray with c_sediment != c_water: exact Fermat d(tau)/dt parity
    buried = np.array([[40.0, 10.0, 22.0]], dtype=float)
    v_buried = np.array([[2.5, -1.0, 1.2]], dtype=float)
    c_w, c_s = 1500.0, 1680.0
    prov_sed_cpp = propagation.SedimentProvider(c_w, sediment_speed=c_s, interface_z=20.0, engine="cpp")
    prov_sed_np = propagation.SedimentProvider(c_w, sediment_speed=c_s, interface_z=20.0, engine="numpy")
    er_out = prov_sed_cpp.eigenrays(tx, buried)
    _, _, _, vq_sc, vp_sc = propagation.two_way_paths(
        prov_sed_cpp, tx, rx, buried, np.array([1.0 + 0.0j]), velocities=v_buried,
        engine="cpp", exact_ray_doppler=True, target_sound_speed=np.array([c_s])
    )
    _, _, _, vq_sn, vp_sn = propagation.two_way_paths(
        prov_sed_np, tx, rx, buried, np.array([1.0 + 0.0j]), velocities=v_buried,
        engine="numpy", exact_ray_doppler=True, target_sound_speed=np.array([c_s])
    )
    np.testing.assert_allclose(vq_sc, vq_sn, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vp_sc, vp_sn, rtol=1e-12, atol=1e-12)
    # Check Fermat travel-time rate: (vq . u_launch) / c_w == (v_buried . u_arrival) / c_s
    dtau_fermat = float(np.dot(v_buried[0], er_out.arrival[0, 0])) / c_s
    dtau_synth = float(np.dot(vq_sc[0], er_out.launch[0, 0])) / c_w
    assert abs(dtau_synth - dtau_fermat) < 1e-13


def _simple_baseband_record(n_ch: int = 4, fs: float = 4000.0, start_s: float = 7.9, n_smp: int = 1600) -> gs.PingRecord:
    rec = gs.PingRecord()
    rec.transmit.time_ns = 10_000_000_000
    rec.environment.sound_speed = 1500.0
    rec.transmit.waveform.type = gs.WaveformType.Cw
    rec.transmit.waveform.f_start = 2000.0
    rec.transmit.waveform.f_stop = 2000.0
    rec.transmit.waveform.duration = 0.1
    rec.transmit.waveform.amplitude = 1.0e5
    tx_el = core.Element()
    tx_el.lever_arm = (2.0, 0.0, 0.0)
    rec.geometry.tx = tx_el
    rx_els = []
    for i in range(n_ch):
        el = core.Element()
        el.lever_arm = (-4.0 + 2.5 * i, 0.5, 0.0)
        rx_els.append(el)
    rec.geometry.rx = rx_els
    rec.samples.sample_rate = fs
    rec.samples.start_time = start_s
    rec.samples.center_frequency = 2000.0
    rec.samples.array = np.zeros((n_ch, n_smp), dtype=np.complex64)
    rec.set_default_channel_tables()
    return rec


def test_sub_ping_ins_trajectory_and_retarded_target_kinematics():
    # 1. Default 0-ULP preservation when navigation.ins is empty and q_accel/p_accel are omitted
    rec_plain = _simple_baseband_record()
    rec_flag = _simple_baseband_record()
    q = np.array([[6000.0, 100.0, 0.0]], dtype=float)
    amp = np.array([1.0 + 0.0j])
    vq = np.array([[-5.0, 0.0, 0.0]], dtype=float)
    core.synthesize_into(rec_plain, q, q, amp, vq, vq, use_ins_trajectory=False)
    core.synthesize_into(rec_flag, q, q, amp, vq, vq, use_ins_trajectory=True)
    assert np.array_equal(rec_plain.samples.array, rec_flag.samples.array)

    # 2. Sub-ping maneuvering ownship INS turn shifts arrival window & lever-arm inter-channel phase
    own_buf = core.PoseRingBuffer(30.0)
    R_turn = 100.0
    omega = 0.08  # rad/s turn during 8 s two-way travel time!
    for k in range(250):
        t = 0.1 * k
        psi = omega * (t - 10.0)
        pos = (R_turn * np.sin(psi), R_turn * (1.0 - np.cos(psi)), 0.0)
        vel = (R_turn * omega * np.cos(psi), R_turn * omega * np.sin(psi), 0.0)
        own_buf.push_state(t, position=pos, rpy=(0.0, 0.0, psi), velocity=vel, rates=(0.0, 0.0, omega))

    p10 = own_buf.at(10.0)
    pose10 = simulator.make_pose(p10.position, p10.rpy, p10.velocity, p10.rates)

    rec_straight = _simple_baseband_record()
    rec_straight.geometry.tx_pose = pose10
    rec_straight.geometry.rx_pose = pose10
    core.synthesize_into(rec_straight, q, q, amp, None, None)

    rec_turn = _simple_baseband_record()
    rec_turn.geometry.tx_pose = pose10
    rec_turn.geometry.rx_pose = pose10
    nav = rec_turn.navigation
    nav.ins = own_buf.slice_ins(10.0, 19.0, dt_resample=0.2)
    rec_turn.navigation = nav
    core.synthesize_into(rec_turn, q, q, amp, None, None)

    # During 8 s at omega = 0.08 rad/s (0.64 rad ~ 36.7 deg turn), y shifts by R*(1 - cos(0.64)) ~ 19.8 m
    # and x shifts vs straight-line 80 m by 100*sin(0.64) - 64 = -4.3 m (~2.9 ms ~ 11.5 samples shift!)
    idx_straight = int(np.argmax(np.abs(rec_straight.samples.array[0])))
    idx_turn = int(np.argmax(np.abs(rec_turn.samples.array[0])))
    assert idx_turn < idx_straight - 8

    # 3. End-to-end simulate_ping with target_pose_buffers eliminates outbound travel lag without double counting
    sonar = SonarModel.load("flank_face_1row")
    scene_t0 = Scene(
        positions=np.array([[6000.0, 0.0, 50.0]], dtype=float),
        amplitudes=np.array([10.0 + 0.0j]),
        velocities=np.array([[10.0, 0.0, 0.0]], dtype=float),
    )
    # Constant-velocity buffer: x(t) = 6000 + 10*t -> at ping t=2.0, x(2.0)=6020, x(t_hit~6.04)=6060.4 m.
    tbuf_cv = core.PoseRingBuffer(40.0)
    for k in range(200):
        t = 0.1 * k
        tbuf_cv.push_state(t, position=(6000.0 + 10.0 * t, 0.0, 50.0), velocity=(10.0, 0.0, 0.0))

    own_static = simulator.make_pose((0.0, 0.0, 50.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    env = {"sound_speed": 1500.0}
    rec_ret = simulator.simulate_ping(
        sonar, own_static, scene_t0,
        environment=env, scenario_time=2.0, noise_rms=0.0, adc=False,
        target_pose_buffers={0: tbuf_cv},
    )
    # Analytical equivalent at ping start t=2.0: scatterer starts ping at x=6020 moving at +10 m/s
    scene_t2_exact = Scene(
        positions=np.array([[6020.0, 0.0, 50.0]], dtype=float),
        amplitudes=np.array([10.0 + 0.0j]),
        velocities=np.array([[10.0, 0.0, 0.0]], dtype=float),
    )
    rec_exact = simulator.simulate_ping(
        sonar, own_static, scene_t2_exact,
        environment=env, scenario_time=0.0, noise_rms=0.0, adc=False,
    )
    # Stop-and-hop baseline frozen at x(2.0)=6020 with v=0 misses the ~40.3 m outbound travel (~53.7 ms)
    scene_stop_hop = Scene(
        positions=np.array([[6020.0, 0.0, 50.0]], dtype=float),
        amplitudes=np.array([10.0 + 0.0j]),
        velocities=np.array([[0.0, 0.0, 0.0]], dtype=float),
    )
    rec_stop_hop = simulator.simulate_ping(
        sonar, own_static, scene_stop_hop,
        environment=env, scenario_time=0.0, noise_rms=0.0, adc=False,
    )
    s_ret = rec_ret.samples.array[0]
    s_ex = rec_exact.samples.array[0]
    s_sh = rec_stop_hop.samples.array[0]
    rel_err = np.linalg.norm(s_ret - s_ex) / max(float(np.linalg.norm(s_ex)), 1e-12)
    assert rel_err < 1e-5
    assert int(np.argmax(np.abs(s_ret))) > int(np.argmax(np.abs(s_sh))) + 15

    # Accelerating target buffer (+2.0 m/s^2 along +x -> 0.5*a*ts^2 ~ +16 m during 4 s outbound leg)
    tbuf_acc = core.PoseRingBuffer(40.0)
    for k in range(200):
        t = 0.1 * k
        tbuf_acc.push_state(
            t,
            position=(6000.0 + 10.0 * t + 1.0 * t**2, 0.0, 50.0),
            velocity=(10.0 + 2.0 * t, 0.0, 0.0),
        )
    rec_acc = simulator.simulate_ping(
        sonar, own_static, scene_t0,
        environment=env, scenario_time=2.0, noise_rms=0.0, adc=False,
        target_pose_buffers={0: tbuf_acc},
    )
    assert int(np.argmax(np.abs(rec_acc.samples.array[0]))) > int(np.argmax(np.abs(s_ret))) + 10

    # End-to-end ownship_pose_buffer through simulate_ping populates record.navigation.ins
    rec_own_buf = simulator.simulate_ping(
        sonar, None, scene_t2_exact,
        environment=env, scenario_time=10.0, noise_rms=0.0, adc=False,
        ownship_pose_buffer=own_buf, ins_rate=10.0,
    )
    assert len(rec_own_buf.navigation.ins) >= 10
    assert abs(rec_own_buf.navigation.ins[0].t) < 1e-12

    if core.cuda_available():
        rec_host_man = simulator.simulate_ping(
            sonar, None, scene_t0,
            environment=env, scenario_time=10.0, noise_rms=0.0, adc=False,
            ownship_pose_buffer=own_buf, target_pose_buffers={0: tbuf_acc},
            ins_rate=20.0, backend=core.Backend.Host,
        )
        rec_cuda_man = simulator.simulate_ping(
            sonar, None, scene_t0,
            environment=env, scenario_time=10.0, noise_rms=0.0, adc=False,
            ownship_pose_buffer=own_buf, target_pose_buffers={0: tbuf_acc},
            ins_rate=20.0, backend=core.Backend.Cuda,
        )
        h_arr = rec_host_man.samples.array
        d_arr = rec_cuda_man.samples.array
        cuda_rel = np.linalg.norm(h_arr - d_arr) / max(float(np.linalg.norm(h_arr)), 1e-12)
        assert cuda_rel < 1e-5



